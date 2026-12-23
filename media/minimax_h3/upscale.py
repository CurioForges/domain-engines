"""H3 潜空间 2× 超分的重引擎(h3 专属环境,子进程):低分辨率去噪完的干净视频潜变量 → 目标分辨率的潜变量。

模型:LBH-123-AI 的 Minimax H3 Latent Upscaler 3D(3D 卷积,3.45 亿参数,fp16 约 0.69G),网络代码原样移植在
``_vendor/latent_resizer3d.py``。调用口径逐步照官方 ComfyUI 节点:按目标潜变量尺寸推等效倍率 → ``(x - mean) / std``
→ 过网络(开时间分块)→ ``* std + mean``。

⚠ 这一步归一化**不能省**:ComfyUI 的 H3 潜变量(``comfy/ldm/minimax/vae.py`` encode 末尾)本来就已按 VAE
``latents_mean/std`` 归一化,与 diffusers 管线里的潜变量同一空间;节点在此之上**再**归一化一次,模型就是在这个
"二次归一化"的空间里训练的。曾误以为可省而直接送入,输出整片 2×2 网格 + 偏粉(2026-09-29 u1)。

放大后的潜变量**不能直接解码**(模型卡明确要求):须在目标分辨率上加噪再修整几步,见 ``video_gen.py`` 的第二遍去噪。
"""
from __future__ import annotations

from typing import Any, Optional

from ...base import BaseModel


class H3LatentUpscaleEngine(BaseModel):
    """``(1, 24, T, h, w)`` 归一化潜变量(CPU)→ ``(1, 24, T, H, W)``(CPU,float32)。只放大空间,时间维不变。"""

    HEAVY_INFERENCE = True
    ENV = "h3"
    VRAM_GB = 4.0       # 权重 0.69G + 512 通道激活(时间分块 32 帧);实测见设计文档 §11

    def __init__(self) -> None:
        super().__init__()
        self.device = "cuda:0"

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        import json

        import torch
        from safetensors.torch import load_file

        from . import _common as C
        from ._vendor.latent_resizer3d import LatentResizer3D, _detect_arch, _extract_upscaler_sd

        path = C.ensure_upscaler()
        sd = _extract_upscaler_sd(load_file(str(path), device="cpu"))
        cfg = _detect_arch(sd)
        model = LatentResizer3D(**cfg)
        model.load_state_dict(sd, strict=True)
        self.model = model.to(self.device, torch.float16).eval().requires_grad_(False)
        cfg_vae = json.loads((C.base_dir() / "vae" / "config.json").read_text())    # 与节点内置的 24 通道统计量同值
        self._stats = tuple(torch.tensor(cfg_vae[k], dtype=torch.float32).view(1, -1, 1, 1, 1)
                            for k in ("latents_mean", "latents_std"))
        self._model_source = str(path)

    def _infer_impl(self, latents: Any, height: int, width: int) -> Any:
        """
        Args:
            latents: 第一遍去噪产出的干净视频潜变量(归一化空间)。
            height / width: 目标潜变量尺寸(像素 / 16)。
        """
        import torch

        _, _, t, h, w = latents.shape
        if height < h or width < w:
            raise ValueError(f"只支持放大:{h}x{w} → {height}x{width}")
        scale = (width / w + height / h) / 2.0            # 节点的等效倍率口径
        mean, std = self._stats
        with torch.inference_mode():
            x = latents.to(self.device, torch.float16)
            m, s = mean.to(x), std.to(x)
            x = ((x - m) / s).contiguous()
            out = self.model(x, scale=scale, target_size=(t, height, width), enable_chunking=True)
            out = out * s + m
        return out.float().cpu()
