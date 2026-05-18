"""FLUX.1-Kontext 图片编辑引擎。

职责：接收封面图 + 中文标题，将图中英文标题替换为中文后输出。
使用 device_map="auto" 自动跨双卡分片，支持 2×16GB 配置。
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

import torch

from .base import BaseModel
from src.common import logger
from src.common.config import get_models_dir


class FluxKontextEngine(BaseModel):
    """FLUX.1-Kontext-dev 本地图片编辑引擎。

    使用 Accelerate device_map="auto" 跨 GPU 分片，无需手动指定设备。
    模型约 24GB（bfloat16），2×16GB 可正常运行。

    用法：
        with FluxKontextEngine() as engine:
            out = engine.infer(
                image=Path("cover.jpg"),
                prompt="Replace the English title with Chinese text: 深度学习入门",
                output_path=Path("cover_zh.png"),
            )
    """

    _MODEL_NAME = "black-forest-labs/FLUX.1-Kontext-dev"

    _INFERENCE_PARAMS = {
        "num_inference_steps": 12,  # 擦除任务，12 步质量足够；完整生成建议 28
        # Kontext 已对输入图条件化，guidance 不需要太高，2.5 是官方推荐起点
        "guidance_scale": 2.5,
    }

    def __init__(self, model_id: Optional[str] = None) -> None:
        super().__init__()
        self.model_name = model_id or self._MODEL_NAME
        # device_map="auto" 由 Accelerate 管理分片，self.device 仅作日志标记
        self.device = "auto"

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        """加载 FLUX-Kontext pipeline，跨双卡自动分片。

        device_id 由基类传入，但 device_map="auto" 时忽略该参数，
        由 Accelerate 根据实际显存自动分配每层落点。
        """
        from diffusers import FluxKontextPipeline  # type: ignore[import]
        from src.common.config import get_hf_token

        local_model_dir = get_models_dir() / "flux-kontext"
        hf_cache_root = Path(os.environ.get("HF_HUB_CACHE", str(get_models_dir() / "hf_cache")))
        hf_cached_dir = hf_cache_root / f"models--{self.model_name.replace('/', '--')}"

        load_kwargs: dict = dict(
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )

        # 8-bit 量化：bitsandbytes 可用时载入 INT8 模型，显存占用 24GB → ~12GB
        # bitsandbytes 不支持 device_map="balanced" 跨卡 offload，量化时单卡加载
        # 无量化时启用 device_map="balanced" 双卡均分
        # diffusers >= 0.33 要求用 PipelineQuantizationConfig 而非 transformers BitsAndBytesConfig
        _use_bnb = False
        try:
            import bitsandbytes  # noqa: F401
            try:
                from diffusers import PipelineQuantizationConfig
                load_kwargs["quantization_config"] = PipelineQuantizationConfig(
                    quant_backend="bitsandbytes_8bit",
                    quant_kwargs={"load_in_8bit": True},
                )
            except (ImportError, TypeError, ValueError):
                from transformers import BitsAndBytesConfig
                load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            _use_bnb = True
        except ImportError:
            # bitsandbytes 不可用：全精度 24GB，需双卡均分
            load_kwargs["device_map"] = "balanced"

        if local_model_dir.exists():
            # 手动放置的本地权重目录
            model_source = str(local_model_dir)
        elif hf_cached_dir.exists():
            # 已在 HF cache 中，离线加载无需 token
            model_source = self.model_name
            load_kwargs["local_files_only"] = True
        else:
            # 首次下载，需要 token（受限仓库）
            model_source = self.model_name
            token = get_hf_token()
            if not token:
                raise RuntimeError(
                    "FLUX.1-Kontext-dev 是受限仓库，需要 HuggingFace token。\n"
                    "在 config.toml [huggingface] token 或环境变量 HUGGINGFACE_TOKEN 中配置。\n"
                    "并在 https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev 接受协议。"
                )
            load_kwargs["token"] = token

        self.model = FluxKontextPipeline.from_pretrained(model_source, **load_kwargs)

        self.model.enable_vae_slicing()

        # torch.compile 与 8-bit 量化不兼容，有 bitsandbytes 时跳过
        if not _use_bnb:
            try:
                self.model.transformer = torch.compile(
                    self.model.transformer, mode="reduce-overhead", fullgraph=False,
                )
            except Exception as exc:
                logger.warning("torch.compile 失败，跳过: %s", exc, layer="引擎层")

        self._model_source = model_source
        self._model_cache_path = (
            str(local_model_dir.resolve())
            if local_model_dir.exists()
            else str(hf_cached_dir.resolve())
        )
        # 压制 FLUX pipeline 在 infer 时打出的尺寸对齐提示（patch-size 对齐行为，非错误）
        logging.getLogger("diffusers.pipelines.flux.pipeline_flux_kontext").setLevel(
            logging.ERROR
        )

    def _infer_impl(  # type: ignore[override]
        self,
        image: Path,
        prompt: str,
        output_path: Path,
        *,
        num_inference_steps: int = _INFERENCE_PARAMS["num_inference_steps"],
        guidance_scale: float = _INFERENCE_PARAMS["guidance_scale"],
        seed: int = 42,
    ) -> Path:
        """编辑封面图：按 prompt 指令替换图中的英文文字。

        Args:
            image:               输入封面图路径。
            prompt:              编辑指令，包含要替换的中文内容。
                                 例："Replace the English title with Chinese: 深度学习"
            output_path:         输出图路径（.png / .jpg）。
            num_inference_steps: 扩散步数，默认 12（擦除任务足够；复杂生成可传 28）。
            guidance_scale:      引导强度，默认 2.5。
            seed:                随机种子，固定可复现。

        Returns:
            已保存的输出图绝对路径。
        """
        from PIL import Image  # type: ignore[import]

        src = Path(image)
        if not src.exists():
            raise FileNotFoundError(f"输入图不存在: {src}")

        dst = Path(output_path)
        dst.parent.mkdir(parents=True, exist_ok=True)

        pil_image = Image.open(src).convert("RGB")
        width, height = pil_image.size

        # device_map="auto" 下 generator 只能绑定 cpu，Accelerate 内部搬卡
        generator = torch.Generator("cpu").manual_seed(seed)

        def _step_callback(pipe, step_index: int, timestep, callback_kwargs: dict):
            self._infer_progress_hint = f"step {step_index + 1}/{num_inference_steps}"
            return {}

        result = self.model(  # type: ignore[misc]
            image=pil_image,
            prompt=prompt,
            height=height,
            width=width,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=generator,
            callback_on_step_end=_step_callback,
        ).images[0]

        # 模型内部会将尺寸对齐到特定倍数，生成后 resize 回原始分辨率
        if result.size != (width, height):
            result = result.resize((width, height), Image.LANCZOS)

        result.save(dst)

        return dst.resolve()

    def _release_resources(self) -> None:
        if self.model is not None:
            del self.model
        if torch.cuda.is_available():
            import gc
            gc.collect()
            # device_map="balanced" 跨双卡分片，逐卡切换 current device 再清缓存
            for i in range(torch.cuda.device_count()):
                with torch.cuda.device(i):
                    torch.cuda.empty_cache()
