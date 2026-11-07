"""QwenImage21TextEncodeEngine:Qwen-Image-2.1 的文本编码器(Qwen3-VL),**bf16 全精度**。

独占运行、跨双卡:该 TE 权重实测 **17G > 单卡 16G**,单卡连权重都装不下,故按层铺满双卡。

**所有前向必须包在 ``torch.inference_mode()`` 里**——这不是优化,是能不能跑的前提:
不关梯度,17G 模型的前向会把整张激活图留在显存里,1.06MP 条件图直接 OOM(15.2G),
关了只要 9.8G。此前被写进记录的一堆"硬约束"(条件图只能 0.26MP、分片配比无解)全是漏掉它
逼出来的假象,详见 ``tmp/qwen21/FINDINGS.md``。

输入:提示词(+可选条件图列表、可选负面)→ 输出 **CPU 张量**(可 pickle 跨引擎、不返 CUDA 张量),
交 [[QwenImage21DenoiseEngine]] 去噪。

**为何能安全拆**:``encode_prompt`` 是官方管线的公开方法,此处不复刻其内部(模板拼接、
``_drop_idx`` 去前缀、image_pad_mask 生成全部走官方代码),只是让它单独占卡跑完就退出。
条件图须由调用方经 ``_common.resize_conditions`` 预 resize,保证与去噪侧看到同一份像素。
"""
from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)

from ...base import BaseModel, load_local_first
from ._common import REPO, TE_MAX_MEMORY, model_dir


class QwenImage21TextEncodeEngine(BaseModel):
    """Qwen3-VL 文本编码(bf16)→ prompt_embeds / mask / image_pad_mask(CPU)。任意域可调用(执行槽串行)。
    
    接口地址：engines.QwenImage21TextEncodeEngine
    
    输入（data 为 JSON 对象）：
      init：构造参数对象，可省略。
      kwargs：推理参数对象，按下方参数填写。
      args：位置参数数组，可省略；与 kwargs 对应同一套推理参数，不重复填写。
    
    构造参数（data.init）：
      无额外参数。
    
    推理参数（data.kwargs）：
      prompt：str；必填。
      images：Optional[list]；可省略，默认 None。
      negative：Optional[str]；可省略，默认 None。
    
    参数与结果说明：
    提示词(+条件图+负面)→ CPU 张量字典。
    
    返回 ``{prompt_embeds, prompt_embeds_mask, image_pad_mask[, negative_*]}``。
    ``image_pad_mask`` **必须一并返回并下传**:官方 ``__call__`` 在"给了 embeds 又给了条件图"
    时会检查它(告诉 transformer 哪些位置是图像 token),缺了直接抛错。
    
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

    # 权重 17G + 编码激活(实测单卡峰值 9.8G @1.06MP 条件图、10.2G @1.75MP,双卡合计约 20G)。
    # 声明值**超单卡容量**即基类的模型并行标记:map_concurrent 见状不会每卡起一个实例。
    VRAM_GB = 20.0

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        import torch
        from diffusers import QwenImage21Pipeline
        from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor

        def _load():
            # TE 必须**按层跨双卡分片**(17G > 单卡 16G),这只有 transformers 的 device_map="auto" 能做:
            # diffusers 的 from_pretrained 不认 "auto"(只有 balanced/cuda/cpu),且它是**按组件**分卡——
            # 这里只载一个 TE,balanced 会把 17G 整个压在一张卡上,照样 OOM。故先用 transformers 载好
            # 分片模型,再塞进管线;管线本身不 .to(device),只借它的 encode_prompt 走官方编码路径。
            # max_memory 显式给,让两卡均摊,别把权重堆在 cuda:0 上。
            #
            # 另一条可行路是逐子模块 CPU offload(``pipe.enable_sequential_cpu_offload()``,实测同样
            # 能吃 1.75MP 条件图、峰值仅 2.3G)。这里仍取分片常驻,因为**快 5 倍**:一次编码 1.2s
            # vs 6.7s,而三阶段各自独占卡、显存本就不紧张。
            te = Qwen3VLForConditionalGeneration.from_pretrained(
                str(model_dir()), subfolder="text_encoder", torch_dtype=torch.bfloat16,
                device_map="auto", max_memory=TE_MAX_MEMORY).eval()
            proc = Qwen3VLProcessor.from_pretrained(str(model_dir()), subfolder="processor")
            return QwenImage21Pipeline.from_pretrained(
                str(model_dir()), text_encoder=te, processor=proc,
                transformer=None, vae=None, torch_dtype=torch.bfloat16)

        def _fetch() -> None:
            from huggingface_hub import snapshot_download
            snapshot_download(REPO, local_dir=str(model_dir()), ignore_patterns=["assets/*", "*.md"])

        self.model = load_local_first(_load, fetch=_fetch, desc="Qwen-Image-2.1 文本编码器")
        self._model_source = f"{model_dir()}/text_encoder(bf16)"
        logger.info("QwenImage21TextEncodeEngine: 就绪(bf16,device_map=auto 跨双卡)", extra={'layer': "ENGINES", 'component': "QwenImage21TextEncodeEngine"})

    def _infer_impl(self, prompt: str, images: Optional[list] = None,
                    negative: Optional[str] = None) -> dict[str, Any]:
        """提示词(+条件图+负面)→ CPU 张量字典。

        返回 ``{prompt_embeds, prompt_embeds_mask, image_pad_mask[, negative_*]}``。
        ``image_pad_mask`` **必须一并返回并下传**:官方 ``__call__`` 在"给了 embeds 又给了条件图"
        时会检查它(告诉 transformer 哪些位置是图像 token),缺了直接抛错。
        """
        if self.model is None:
            raise RuntimeError("QwenImage21TextEncodeEngine 未加载(请在 with 上下文内调用)")
        if not str(prompt).strip():
            raise ValueError("prompt 为空:编码需明确提示词")

        import torch

        def _enc(text: str) -> tuple:
            # mask 可能是 None:官方在"无 padding(单条提示词)"时主动置空——全 1 的 mask 不携带信息,
            # 且有注意力后端直接拒绝它。故此处不可无条件 .cpu(),下游也须容 None。
            # inference_mode 不可省:见模块文档串,漏了就是 OOM。
            with torch.inference_mode():
                pe, mask, pad = self.model.encode_prompt(prompt=text, image=images or None)
            cpu = lambda t: t.cpu() if t is not None else None
            return cpu(pe), cpu(mask), cpu(pad)

        pe, mask, pad = _enc(prompt)
        res: dict[str, Any] = {"prompt_embeds": pe, "prompt_embeds_mask": mask,
                               "image_pad_mask": pad}
        if negative:
            # 正负两次编码之间清一次缓存:视觉塔激活是峰值大头,条件图越大越吃,
            # 让分配器把第一次的碎片还回去,第二次(负面提示词更长)拿连续块更稳。
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            npe, nmask, npad = _enc(negative)
            res.update(negative_prompt_embeds=npe, negative_prompt_embeds_mask=nmask,
                       negative_image_pad_mask=npad)
        return res
