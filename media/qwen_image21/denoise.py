"""QwenImage21DenoiseEngine:transformer 去噪(+条件图 VAE 编码),**不载文本编码器**,出**潜变量**。

吃 [[QwenImage21TextEncodeEngine]] 产的 embeds → 跑官方 ``__call__`` → ``output_type="latent"``
直接返回潜变量,**不做 VAE 解码**(解码交 [[QwenImage21DecodeEngine]] 独占整卡跑)。

显存账(bf16):transformer 13.2G **单卡装不下**——16G 卡扣掉权重只剩 ~2.5G,而"1.06MP 条件图
+ 1.41MP 出图"的联合序列有一万多 token,实测直接 OOM。故 transformer 与 TE 同法**按层跨双卡**,
VAE(1.3G)钉在执行设备 cuda:0。实测峰值 12.1G/卡。
解码那一下的大块激活(实测 2560×1440 要一次 3.96G)**不在本引擎发生**(交解码引擎)→ 去噪阶段
不必开 vae tiling,也就没有分块接缝。

**唯一的非官方处**:官方 ``__call__`` 没有 ``image_pad_mask`` 入参,而"传 embeds + 传条件图"
时它内部又强制要这个 mask → 编辑模式下无法从外部喂预编码 embeds。解法是**替换实例上的
``encode_prompt``**,让它按提示词原样回填预编码张量:``__call__`` 其余每一行(条件图 resize、
VAE 编码、latent 打包、时间步、CFG、去噪循环)**全部走官方代码,一行没动**。比复刻整条管线安全得多。
"""
from __future__ import annotations

import time
from typing import Any, Optional

from atelier_runtime import logger

from ...base import BaseModel, load_local_first
from ._common import (LORA_FILE, LORA_REPO, OUTPUT_RESOLUTION, REPO, TR_MAX_MEMORY, TURBO_SIGMAS,
                      TURBO_STEPS, lora_dir, model_dir)


class QwenImage21DenoiseEngine(BaseModel):
    """transformer + VAE(仅编码用)→ 潜变量。仅管线上下文可用。
    
    接口地址：engines.QwenImage21DenoiseEngine
    
    输入（data 为 JSON 对象）：
      init：构造参数对象，可省略。
      kwargs：推理参数对象，按下方参数填写。
      args：位置参数数组，可省略；与 kwargs 对应同一套推理参数，不重复填写。
    
    构造参数（data.init）：
      device_id：Optional[int]；可省略，默认 None。
      turbo：bool；可省略，默认 True。
    
    推理参数（data.kwargs）：
      prompt_embeds：Any；必填。
      prompt_embeds_mask：Any；必填。
      image_pad_mask：Any；必填。
      images：Optional[list]；可省略，默认 None。
      negative_prompt_embeds：Any；可省略，默认 None。
      negative_prompt_embeds_mask：Any；可省略，默认 None。
      negative_image_pad_mask：Any；可省略，默认 None。
      size：Optional[tuple[int, int]]；可省略，默认 None。
      steps：int；可省略，默认 40。
      cfg：float；可省略，默认 4.0。
      seed：int；可省略，默认 0。
      output_resolution：int；可省略，默认 OUTPUT_RESOLUTION。
    
    参数与结果说明：
    预编码 embeds(+可选条件图)→ ``{"latents": CPU 张量, "size": (W,H)}``。
    
    ``images`` 给了就是**编辑模式**、不给就是**文生图**——由官方 ``__call__`` 按 ``image is not None``
    自动切换,本引擎不做特殊处理。
    
    返回值：
      dict[str, Any]
      普通值直接返回；图像、数组和张量返回引擎域文件引用，可传给后续引擎还原。
    
    执行约定：
      本域内串行完成加载、推理和资源释放；失败返回 execution_failed。
      call_id 可选，用于业务调用去重与取消；不传时采用内核 message_id。
      job_id、attempt、step 为可选审计字段。模型依赖与权重在实际调用时检查。
    """

    HEAVY_INFERENCE = True
    MODEL_PARALLEL = True
    ENV = 'hf5-media'

    # transformer 13.2G + vae 1.3G + 去噪激活(实测单卡峰值 12.1G,双卡合计约 18G);
    # 不含解码大块(已拆给解码引擎)。声明值**超单卡容量**即基类的模型并行标记。
    VRAM_GB = 18.0

    def __init__(self, device_id: Optional[int] = None, turbo: bool = True) -> None:
        super().__init__()
        self.turbo = bool(turbo)
        # 本引擎是**模型并行**的:权重按层铺在全部可见卡上,管线执行设备锚定 cuda:0。
        # 基类的 device_id 是"给这个引擎挑一张卡"的单卡语义,对它没有意义 —— 不假装尊重,
        # 明着记一条日志。(基类补多卡声明后此处应改为由基类表达,见模块文档串。)
        if device_id is not None and device_id != 0:
            logger.warning("QwenImage21DenoiseEngine: 忽略 device_id=%s——本引擎跨卡分片,"
                           "执行设备固定 cuda:0", device_id,
                           layer="ENGINES", component="QwenImage21DenoiseEngine")
        self.device = "cuda:0"

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        import torch
        from diffusers import (AutoencoderKLQwenImage21, QwenImage21Pipeline,
                               QwenImage21Transformer2DModel)

        def _load():
            # transformer 13.2G 单卡装不下(见模块文档串)→ 与 TE 同法按层跨双卡。
            # diffusers 的模型类同样吃 accelerate 的 device_map;管线级 balanced 不行,
            # 它是**按组件**分卡,对单个大组件无能为力。
            tr = QwenImage21Transformer2DModel.from_pretrained(
                str(model_dir()), subfolder="transformer", torch_dtype=torch.bfloat16,
                device_map="auto", max_memory=TR_MAX_MEMORY)
            # VAE 必须与管线执行设备(cuda:0)同卡:官方 __call__ 把条件图张量搬到 _execution_device
            # 再喂 vae,放另一张卡直接 "found at least two devices"。
            vae = AutoencoderKLQwenImage21.from_pretrained(
                str(model_dir()), subfolder="vae", torch_dtype=torch.bfloat16).to("cuda:0")
            # 只把 **text_encoder** 置 None(省 17G,条件由上游 embeds 给);**processor 必须给**——
            # 管线 __init__ 就用它 apply_chat_template 推导 _drop_idx,置 None 会直接构造失败。
            # processor 是纯 CPU 分词器(几十 MB),不占显存。
            from transformers import Qwen3VLProcessor
            proc = Qwen3VLProcessor.from_pretrained(str(model_dir()), subfolder="processor")
            if self.turbo:
                # ⚠ 必须用**模型级** load_lora_adapter,不可用 pipe.load_lora_weights:
                # 后者把 device_map 分片**误判成 sequential CPU offload**(两者同为 AlignDevicesHook,
                # diffusers 只看钩子类型),会拆掉分片再"恢复"成真的 CPU offload —— 实测显存掉到
                # 3.2G、另一张卡空闲、每步慢 3 倍。模型级方法的 _pipeline 默认 None,整段检测跳过。
                tr.load_lora_adapter(str(lora_dir()), weight_name=LORA_FILE, prefix="transformer")
            # 管线整体**不 .to(device)**:transformer 已分片、vae 已就位,搬运会把分片拆坏。
            pipe = QwenImage21Pipeline.from_pretrained(
                str(model_dir()), text_encoder=None, processor=proc,
                transformer=tr, vae=vae, torch_dtype=torch.bfloat16)
            if self.turbo:
                # 必须换 LoRA 自带的 scheduler:基座 shift_terminal=0.02 会毁掉最后一步。
                from diffusers import FlowMatchEulerDiscreteScheduler
                pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
                    str(lora_dir()), subfolder="scheduler")
            return pipe

        def _fetch() -> None:
            from huggingface_hub import snapshot_download
            snapshot_download(REPO, local_dir=str(model_dir()), ignore_patterns=["assets/*", "*.md"])
            if self.turbo:
                snapshot_download(LORA_REPO, local_dir=str(lora_dir()),
                                  allow_patterns=[LORA_FILE, "scheduler/*"])

        pipe = load_local_first(_load, fetch=_fetch, desc="Qwen-Image-2.1 去噪")
        pipe.set_progress_bar_config(disable=True)
        self.model = pipe
        self._model_source = f"{model_dir()}/transformer(bf16)"
        shards = getattr(pipe.transformer, "hf_device_map", {}) or {}
        from collections import Counter
        logger.info("QwenImage21DenoiseEngine: 就绪 transformer 分片=%s vae=cuda:0 turbo=%s(无 TE,不解码)",
                    dict(Counter(shards.values())) or "单卡", self.turbo,
                    layer="ENGINES", component="QwenImage21DenoiseEngine")

    def _infer_impl(  # type: ignore[override]
        self,
        prompt_embeds: Any,
        prompt_embeds_mask: Any,
        image_pad_mask: Any,
        images: Optional[list] = None,
        negative_prompt_embeds: Any = None,
        negative_prompt_embeds_mask: Any = None,
        negative_image_pad_mask: Any = None,
        size: Optional[tuple[int, int]] = None,
        steps: int = 40,
        cfg: float = 4.0,
        seed: int = 0,
        output_resolution: int = OUTPUT_RESOLUTION,
    ) -> dict[str, Any]:
        """预编码 embeds(+可选条件图)→ ``{"latents": CPU 张量, "size": (W,H)}``。

        ``images`` 给了就是**编辑模式**、不给就是**文生图**——由官方 ``__call__`` 按 ``image is not None``
        自动切换,本引擎不做特殊处理。
        """
        import torch
        if self.model is None:
            raise RuntimeError("QwenImage21DenoiseEngine 未加载(请在 with 上下文内调用)")

        dev = self.model._execution_device
        # mask 可能为 None(官方在无 padding 时主动置空,见编码引擎注释)→ 搬运须容 None
        def _to(t: Any) -> Any:
            return t.to(dev) if t is not None else None

        pos = (_to(prompt_embeds), _to(prompt_embeds_mask), _to(image_pad_mask))
        neg = None
        if negative_prompt_embeds is not None:
            neg = (_to(negative_prompt_embeds), _to(negative_prompt_embeds_mask),
                   _to(negative_image_pad_mask))

        # 替换实例上的 encode_prompt:__call__ 先取正向、再取负向(见官方源码调用顺序),
        # 这里按到来顺序回填,不看入参内容,避免与提示词文本耦合。
        pending = [pos] + ([neg] if neg is not None else [])
        seen: list[int] = []

        def _stub(*_a: Any, **_kw: Any) -> tuple:
            i = min(len(seen), len(pending) - 1)
            seen.append(i)
            return pending[i]

        self.model.encode_prompt = _stub                      # type: ignore[method-assign]
        try:
            # turbo:步数/sigmas/cfg 由 LoRA 的训练配置决定,**不接受调用方覆盖**——
            # 动低噪三节点会让每张图明显变软,开 CFG 官方明说"does not help"。
            # 正常路径下上游(ImageGenEngine)已解析好,这里同值静默;若真收到别的值,
            # 说明有调用方绕过了上游,显式告警而不是无声改写(否则日志会自相矛盾)。
            if self.turbo:
                if (steps, cfg) != (TURBO_STEPS, 1.0):
                    logger.warning("QwenImage21DenoiseEngine: turbo 锁定 步=%d cfg=1.0,"
                                   "忽略传入的 步=%d cfg=%.1f", TURBO_STEPS, steps, cfg,
                                   layer="ENGINES", component="QwenImage21DenoiseEngine")
                steps, cfg = TURBO_STEPS, 1.0
            kw: dict[str, Any] = {"output_type": "latent", "return_dict": False,
                                  "num_inference_steps": int(steps), "true_cfg_scale": float(cfg),
                                  "output_resolution": int(output_resolution),
                                  "generator": torch.Generator(device="cpu").manual_seed(int(seed))}
            if self.turbo:
                kw["sigmas"] = list(TURBO_SIGMAS)
            if size is not None:
                kw["width"], kw["height"] = int(size[0]), int(size[1])
            if images:
                kw["image"] = images
            # prompt 仍要给(官方会据它判空/走 encode_prompt),内容被 _stub 忽略。
            kw["prompt"] = " "
            if neg is not None:
                kw["negative_prompt"] = " "
            t0 = time.monotonic()
            with torch.inference_mode():
                out = self.model(**kw)
        finally:
            del self.model.encode_prompt                      # 还原官方方法,避免污染后续调用

        latents = out[0] if isinstance(out, tuple) else out
        w, h = (size if size is not None else (output_resolution, output_resolution))
        logger.info("QwenImage21DenoiseEngine: 出潜变量 %dx%d 步=%d cfg=%.1f %s 耗时=%.1fs",
                    w, h, steps, cfg, "编辑" if images else "文生图", time.monotonic() - t0,
                    layer="ENGINES", component="QwenImage21DenoiseEngine")
        return {"latents": latents.cpu(), "size": (w, h)}
