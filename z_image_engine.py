from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch

from .base import BaseModel
from src.common import logger
from src.common.config import get_models_dir


class ZImageEngine(BaseModel):
    """Z-Image 本地生成引擎（Diffusers）。

    与项目内其他重引擎保持一致：
    - 通过 ``with ZImageEngine() as e`` 管理加载/释放
    - 优先从本地模型目录加载，避免在线拉取影响稳定性
    """

    _MODEL_NAME = "Tongyi-MAI/Z-Image"

    def __init__(self, model_id: Optional[str] = None, device_id: Optional[int] = None):
        super().__init__()
        self.model_name = model_id or self._MODEL_NAME
        if device_id is not None:
            self.device = f"cuda:{device_id}" if device_id >= 0 else "cpu"

    @staticmethod
    def _best_dtype(device: str) -> torch.dtype:
        if not device.startswith("cuda") or not torch.cuda.is_available():
            return torch.float32
        gpu_idx = int(device.split(":")[-1]) if ":" in device else 0
        major, _minor = torch.cuda.get_device_capability(gpu_idx)
        return torch.bfloat16 if major >= 8 else torch.float16

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        from diffusers import ZImagePipeline  # type: ignore[import]

        local_device = device_id if device_id is not None else self.device
        local_dtype = self._best_dtype(str(local_device))
        local_model_dir = get_models_dir() / "z-image"
        model_source = str(local_model_dir) if local_model_dir.exists() else self.model_name

        self.model = ZImagePipeline.from_pretrained(
            model_source,
            torch_dtype=local_dtype,
            low_cpu_mem_usage=False,
        )
        self.model.to(local_device)
        self._model_source = model_source
        if local_model_dir.exists():
            self._model_cache_path = str(local_model_dir.resolve())
        else:
            self._model_cache_path = str(Path("checkpoints/hf_cache").resolve())
        logger.info(
            "Z-Image 加载完成 source=%s device=%s dtype=%s",
            model_source,
            local_device,
            str(local_dtype).replace("torch.", ""),
            layer="ENGINE",
            component="ZImageEngine",
        )

    def _infer_impl(  # type: ignore[override]
        self,
        prompt: str,
        *,
        output_path: Path,
        negative_prompt: str = "",
        height: int = 1280,
        width: int = 720,
        num_inference_steps: int = 50,
        guidance_scale: float = 4.0,
        cfg_normalization: bool = False,
        seed: int = 42,
    ) -> dict:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt 不能为空")

        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)

        gen_device = "cuda" if str(self.device).startswith("cuda") else "cpu"
        generator = torch.Generator(gen_device).manual_seed(int(seed))
        image = self.model(
            prompt=prompt,
            negative_prompt=negative_prompt,
            height=int(height),
            width=int(width),
            cfg_normalization=bool(cfg_normalization),
            num_inference_steps=int(num_inference_steps),
            guidance_scale=float(guidance_scale),
            generator=generator,
        ).images[0]  # pyright: ignore[reportAttributeAccessIssue]
        image.save(output)

        logger.info(
            "Z-Image 生成完成 path=%s size=%sx%s steps=%s guidance=%.2f",
            output,
            width,
            height,
            num_inference_steps,
            guidance_scale,
            layer="ENGINE",
            component="ZImageEngine",
        )
        return {"path": str(output.resolve())}

    def _release_resources(self) -> None:
        if self.model is not None:
            del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

