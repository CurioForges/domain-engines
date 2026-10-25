"""FireRedDiffuseEngine:FireRed-Image-Edit 扩散(transformer GGUF + vae + Lightning),**不含文本编码器**。

吃 [[QwenImageTextEncodeEngine]] 产的 embeds(bf16 全精度文字条件)+ 原封面图 → 成品图。因不载
TE,transformer(Q4 GGUF ~13G)+ vae + Lightning 适配器 **全常驻单卡**(~14.3G,vae tiling 压住解码
激活峰值)→ 干净、无跨卡桥接,且 VRAM_GB<单卡容量 → **可走 map_concurrent 两卡各一张图并行**
(CoverEngine 4 比例分卡跑;各比例像素≤预算 921600,单卡装得下)。

约束/取舍:
· GGUF 量化权重 **无法 fuse_lora**(shape 不匹配)→ Lightning 以适配器常驻(占 ~811MB,已含在 14.3G)。
· 抗碎片 **不用 ``expandable_segments``**(WSL2 下触发 device-not-ready),靠 vae tiling 压低峰值;
  仍紧张时可 ``PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb`` 兜底(略慢)。
· 更高精度档(Q5/Q8)跨卡待解:GGUF 在 diffusers 0.38 **不支持多卡 device_map**(落 CPU);用满
  32G 需换 bnb 量化 + device_map(另议)。默认 Lightning 8 步 + cfg=2。
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Optional

from ...base import BaseModel, fetch_hf, load_local_first
from atelier_core.core import logger
from ._common import (BASE_REPO, CFG_REPO, GGUF_FILE, GGUF_REPO, LIGHT_FILE,
                      LORA_ZOO, firered_dir)


class FireRedDiffuseEngine(BaseModel):
    """FireRed 扩散(GGUF transformer + vae + Lightning),吃 embeds 出图。仅管线上下文可用。
    
    接口地址：engines.FireRedDiffuseEngine
    
    输入（data 为 JSON 对象）：
      init：构造参数对象，可省略。
      kwargs：推理参数对象，按下方参数填写。
      args：位置参数数组，可省略；与 kwargs 对应同一套推理参数，不重复填写。
    
    构造参数（data.init）：
      device_id：Optional[int]；可省略，默认 None。
    
    推理参数（data.kwargs）：
      image：Any；必填。
      prompt_embeds：Any；必填。
      prompt_embeds_mask：Any；必填。
      negative_prompt_embeds：Any；可省略，默认 None。
      negative_prompt_embeds_mask：Any；可省略，默认 None。
      output：str | Path | None；可省略，默认 None。
      size：tuple[int, int]；可省略，默认 (1280, 720)。
      steps：Optional[int]；可省略，默认 None。
      cfg：Optional[float]；可省略，默认 None。
      seed：int；可省略，默认 0。
    
    参数与结果说明：
    embeds(编码引擎产)+ 原图 → 成品图 {"image": PIL[, "output": 路径]}。恒 8 步 Lightning。
    
    返回值：
      dict[str, Any]
      普通值直接返回；图像、数组和张量返回引擎域文件引用，可传给后续引擎还原。
    
    执行约定：
      本域内串行完成加载、推理和资源释放；失败返回 execution_failed。
      call_id 可选，用于业务调用去重与取消；不传时采用内核 message_id。
      job_id、attempt、step 为可选审计字段。模型依赖与权重在实际调用时检查。
    """

    ENV = 'hf5-media'

    HEAVY_INFERENCE = True
    VRAM_GB = 14.0            # Q4 GGUF(~13G)+ vae 单卡常驻;< 单卡容量 → map_concurrent 可两卡各一张并行
    _STEPS = 8
    _CFG = 2.0

    # 设备不硬编码:单次 infer 由 BaseModel 选最优卡;map_concurrent 每 worker 钉一张卡(device_id 注入)。
    def __init__(self, device_id: Optional[int] = None) -> None:
        super().__init__()
        if device_id is not None:
            self.device = f"cuda:{device_id}" if device_id >= 0 else "cpu"

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        import torch
        from huggingface_hub import hf_hub_download, snapshot_download
        from diffusers import (GGUFQuantizationConfig, QwenImageEditPlusPipeline,
                               QwenImageTransformer2DModel)

        d = firered_dir()
        gguf, light = d / GGUF_FILE, d / LIGHT_FILE
        dev = str(device_id if device_id is not None else self.device)

        def _fetch() -> None:
            # GGUF/Lightning 是 firered_dir 下的散文件(非 HF 缓存布局)→ 只补缺;HF 缓存部分由联网重载自补
            for f, repo in ((gguf, GGUF_REPO), (light, LORA_ZOO)):
                if not f.exists():
                    fetch_hf(repo, f.name, d, desc="FireRed 封面权重")

        def _load():
            base = snapshot_download(BASE_REPO)
            cfg_dir = os.path.dirname(hf_hub_download(CFG_REPO, "transformer/config.json"))
            transformer = QwenImageTransformer2DModel.from_single_file(
                str(gguf), quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
                config=cfg_dir, torch_dtype=torch.bfloat16)
            # 不载文本编码器(text_encoder=None):文字条件由编码引擎产 embeds 传入,此处跳过 VL。
            pipe = QwenImageEditPlusPipeline.from_pretrained(
                base, transformer=transformer, text_encoder=None, torch_dtype=torch.bfloat16)
            # 单卡常驻:transformer + vae 全在同一张卡(无 TE,Q4 ~13G+vae 单卡够)。无 offload/无跨卡 _wrap
            # → 干净、快,且 map_concurrent 每 worker 钉一张卡即可两图并行(数据并行,VRAM_GB<单卡容量)。
            pipe.to(dev)
            pipe.load_lora_weights(str(d), weight_name=LIGHT_FILE, adapter_name="light")
            return pipe

        # 本地优先:缓存与散文件齐则离线直载;缺/残才兜底(补散文件 + 联网重载补 HF 缓存)
        pipe = load_local_first(_load, fetch=_fetch, desc="FireRed 封面扩散")
        pipe.set_adapters(["light"], adapter_weights=[1.0])
        # 单卡常驻本差 388MiB(碎片:871MiB reserved-but-unallocated 拿不来)。vae tiling+slicing 压低
        # 解码激活峰值;抗碎片靠 PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb(非 expandable_segments,
        # 后者在 WSL2 触发 device-not-ready)。GGUF 量化权重无法 fuse_lora(shape 不匹配),LoRA 常驻。
        pipe.vae.enable_slicing()
        pipe.vae.enable_tiling()
        pipe.set_progress_bar_config(disable=True)
        self.model = pipe
        self._model_source = str(gguf)

        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("FireRedDiffuseEngine: 就绪 单卡常驻=%s(无 TE)cfg=%.1f 步=%d",
                    dev, self._CFG, self._STEPS,
                    layer="ENGINES", component="FireRedDiffuseEngine")

    def _infer_impl(  # type: ignore[override]
        self,
        image: Any,
        prompt_embeds: Any,
        prompt_embeds_mask: Any,
        negative_prompt_embeds: Any = None,
        negative_prompt_embeds_mask: Any = None,
        output: str | Path | None = None,
        size: tuple[int, int] = (1280, 720),
        steps: Optional[int] = None,
        cfg: Optional[float] = None,
        seed: int = 0,
    ) -> dict[str, Any]:
        """embeds(编码引擎产)+ 原图 → 成品图 {"image": PIL[, "output": 路径]}。恒 8 步 Lightning。"""
        import torch
        from PIL import Image
        if self.model is None:
            raise RuntimeError("FireRedDiffuseEngine 未加载(请在 with 上下文内调用)")

        src = image if isinstance(image, Image.Image) else Image.open(Path(image))
        src = src.convert("RGB")
        w, h = size
        scfg = self._CFG if cfg is None else float(cfg)
        ssteps = self._STEPS if steps is None else int(steps)
        dit = self.model._execution_device        # 常驻单卡的执行设备
        kw: dict[str, Any] = {
            "prompt_embeds": prompt_embeds.to(dit),
            "prompt_embeds_mask": prompt_embeds_mask.to(dit) if prompt_embeds_mask is not None else None,
        }
        if scfg > 1 and negative_prompt_embeds is not None:
            kw["negative_prompt_embeds"] = negative_prompt_embeds.to(dit)
            kw["negative_prompt_embeds_mask"] = (negative_prompt_embeds_mask.to(dit)
                                                 if negative_prompt_embeds_mask is not None else None)

        # Lightning 适配器常驻(GGUF 不可 fuse)→ 恒 8 步加速。
        t0 = time.monotonic()
        with torch.inference_mode():
            res = self.model(
                image=[src], width=int(w), height=int(h),
                num_inference_steps=ssteps, true_cfg_scale=scfg,
                generator=torch.Generator(device="cpu").manual_seed(int(seed)), **kw)

        out_img = res.images[0]
        result: dict[str, Any] = {"image": out_img}
        if output:
            op = Path(output)
            op.parent.mkdir(parents=True, exist_ok=True)
            out_img.save(op, "JPEG", quality=95) if op.suffix.lower() in (".jpg", ".jpeg") \
                else out_img.save(op)
            result["output"] = op
        logger.info("FireRedDiffuseEngine: 出图 %dx%d 步=%d cfg=%.1f Lightning 耗时=%.1fs%s",
                    w, h, ssteps, scfg, time.monotonic() - t0,
                    f" → {Path(output).name}" if output else "",
                    layer="ENGINES", component="FireRedDiffuseEngine")
        return result
