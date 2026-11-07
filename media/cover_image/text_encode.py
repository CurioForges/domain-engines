"""QwenImageTextEncodeEngine:Qwen-Image-Edit 的文本编码器(Qwen2.5-VL-7B),**bf16 全精度**。

独立引擎、单独占卡 → bf16(~15G)在 16G 卡装得下(条件图 resize 到 CONDITION_IMAGE_SIZE≈384px,
编码激活很小),不再需要 8bit 量化 → 中文字形条件不失真、扩散出字干净。

输入:编辑指令(+可选负面)+ 原封面图;输出:**CPU 张量** embeds/mask(可 pickle 跨引擎、
不返 CUDA 张量),交 [[FireRedDiffuseEngine]] 扩散。编码逻辑复刻 diffusers
QwenImageEditPlusPipeline._get_qwen_prompt_embeds(模板/条件图 resize 与管线逐字一致)。
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

from ...base import BaseModel, load_local_first
logger = logging.getLogger(__name__)
from ._common import BASE_REPO

# 与 QwenImageEditPlusPipeline.__init__ 逐字一致(管线版本升级时需对齐)
_TEMPLATE = ("<|im_start|>system\nDescribe the key features of the input image (color, shape, "
             "size, texture, objects, background), then explain how the user's text instruction "
             "should alter or modify the image. Generate a new image that meets the user's "
             "requirements while maintaining consistency with the original input where appropriate."
             "<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n")
_DROP_IDX = 64
_IMG_TAG = "Picture 1: <|vision_start|><|image_pad|><|vision_end|>"


class QwenImageTextEncodeEngine(BaseModel):
    """Qwen2.5-VL 文本编码(bf16 全精度)→ prompt/negative embeds(CPU)。任意域可调用(执行槽串行)。
    
    接口地址：engines.QwenImageTextEncodeEngine
    
    输入（data 为 JSON 对象）：
      init：构造参数对象，可省略。
      kwargs：推理参数对象，按下方参数填写。
      args：位置参数数组，可省略；与 kwargs 对应同一套推理参数，不重复填写。
    
    构造参数（data.init）：
      无额外参数。
    
    推理参数（data.kwargs）：
      instruction：str；必填。
      image：Any；必填。
      negative：Optional[str]；可省略，默认 None。
    
    参数与结果说明：
    编辑指令(+可选负面)+ 原图 → {prompt_embeds, prompt_embeds_mask[, negative_*]}(CPU 张量)。
    条件图按管线口径 resize 到 CONDITION_IMAGE_SIZE 再编码,保证与扩散侧一致。
    
    返回值：
      dict[str, Any]
      普通值直接返回；图像、数组和张量返回引擎域文件引用，可传给后续引擎还原。
    
    执行约定：
      本域内串行完成加载、推理和资源释放；失败返回 execution_failed。
      call_id 可选，用于业务调用去重与取消；不传时采用内核 message_id。
      job_id、attempt、step 为可选审计字段。模型依赖与权重在实际调用时检查。
    """

    MODEL_PARALLEL = True
    ENV = 'hf5-media'

    HEAVY_INFERENCE = True     # 载 7B TE 上 GPU
    VRAM_GB = 15.5             # bf16 Qwen2.5-VL-7B;单独占卡运行(不与扩散共存)

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        import torch
        from huggingface_hub import snapshot_download
        from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2VLProcessor

        def _load():
            base = snapshot_download(BASE_REPO)
            # device_map="auto" 跨双卡分片:本引擎独占运行(不与扩散共存),两卡皆空 → bf16(~15G)+
            # 载入 transient 峰值在 32G 里轻松容下(单卡 16G 装最终权重也够,但载入峰值会溢)。
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                base, subfolder="text_encoder", torch_dtype=torch.bfloat16, device_map="auto").eval()
            return base, model, Qwen2VLProcessor.from_pretrained(base, subfolder="processor")

        # 本地优先:缓存齐则离线直载;缺/残才联网 snapshot_download 补齐后重载
        base, self.model, self.processor = load_local_first(_load, desc="Qwen-Image 文本编码器")
        self._model_source = f"{base}/text_encoder(bf16)"
        logger.info("QwenImageTextEncodeEngine: 就绪(bf16 全精度,device_map=auto 跨卡)", extra={'layer': "ENGINES", 'component': "QwenImageTextEncodeEngine"})

    def _encode(self, prompt: str, cond_img: Any) -> tuple[Any, Any]:
        """一条 prompt + 条件图 → (prompt_embeds, mask),在模型设备上。复刻 _get_qwen_prompt_embeds。"""
        import torch

        txt = [_TEMPLATE.format(_IMG_TAG + prompt)]
        # device_map=auto:输入放首片(cuda:0),accelerate 钩子跨片搬运激活
        mi = self.processor(text=txt, images=[cond_img], padding=True,
                            return_tensors="pt").to("cuda:0")
        with torch.no_grad():
            out = self.model(input_ids=mi["input_ids"], attention_mask=mi["attention_mask"],
                             pixel_values=mi.get("pixel_values"),
                             image_grid_thw=mi.get("image_grid_thw"), output_hidden_states=True)
        hidden = out.hidden_states[-1]
        bmask = mi["attention_mask"].bool()
        valid = bmask.sum(dim=1)
        split = torch.split(hidden[bmask], valid.tolist(), dim=0)
        split = [e[_DROP_IDX:] for e in split]                       # 去模板前缀
        attn = [torch.ones(e.size(0), dtype=torch.long, device=e.device) for e in split]
        n = max(e.size(0) for e in split)
        pe = torch.stack([torch.cat([u, u.new_zeros(n - u.size(0), u.size(1))]) for u in split])
        pem = torch.stack([torch.cat([u, u.new_zeros(n - u.size(0))]) for u in attn])
        return pe.to(torch.bfloat16), pem

    def _infer_impl(self, instruction: str, image: Any,
                    negative: Optional[str] = None) -> dict[str, Any]:
        """编辑指令(+可选负面)+ 原图 → {prompt_embeds, prompt_embeds_mask[, negative_*]}(CPU 张量)。
        条件图按管线口径 resize 到 CONDITION_IMAGE_SIZE 再编码,保证与扩散侧一致。"""
        from PIL import Image
        from diffusers.image_processor import VaeImageProcessor
        from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import (
            CONDITION_IMAGE_SIZE, calculate_dimensions)

        if not str(instruction).strip():
            raise ValueError("instruction 为空:编码需明确编辑指令")
        img = image if isinstance(image, Image.Image) else Image.open(Path(image))
        img = img.convert("RGB")
        cw, ch = calculate_dimensions(CONDITION_IMAGE_SIZE, img.size[0] / img.size[1])
        cond = VaeImageProcessor().resize(img, ch, cw)

        pe, pem = self._encode(instruction, cond)
        res: dict[str, Any] = {"prompt_embeds": pe.cpu(), "prompt_embeds_mask": pem.cpu()}
        if negative:
            ne, nem = self._encode(negative, cond)
            res["negative_prompt_embeds"] = ne.cpu()
            res["negative_prompt_embeds_mask"] = nem.cpu()
        return res
