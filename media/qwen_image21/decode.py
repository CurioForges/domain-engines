"""QwenImage21DecodeEngine:只载 VAE,把潜变量解成像素。独占整卡跑。

拆出来的理由:解码是**单次大块激活**(实测 2560×1440 要一次性 3.96G 连续显存),与 transformer
共卡时必须开 vae tiling 分块才不炸——而分块会留接缝,对满屏小字的图板是实打实的风险。
transformer 退场后这一步能用到近整卡,**中等尺寸即可不开 tiling、无接缝**。

但"独占整卡就一定够"**不成立**:实测 1.75MP 不开 tiling 稳(2.8s),3.69MP 不开就 OOM
(3.96GiB 那一块申请不下来),**必须开**(10.0s)。故 ``tiling`` 保持为显式入参,由编排层
按出图尺寸决定(见 ``_common.DECODE_TILING_MP``),本引擎不自作主张。

解码这 20 行**逐字照搬官方 ``__call__`` 的非 latent 分支**(unpack → 反归一化 → decode →
postprocess)。这里是整套拆分里最容易出暗伤的地方:``latents_mean/std`` 要按 ``z_dim`` reshape
成五维(该 VAE 带时间维),``decode`` 结果末尾要取时间维第 0 帧 —— 漏一处就是噪声或色偏。
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

from ...base import BaseModel, load_local_first
from ._common import REPO, flatten_rgba, model_dir


class QwenImage21DecodeEngine(BaseModel):
    """VAE 解码:潜变量 → 图。任意域可调用(执行槽串行)。
    
    接口地址：engines.QwenImage21DecodeEngine
    
    输入（data 为 JSON 对象）：
      init：构造参数对象，可省略。
      kwargs：推理参数对象，按下方参数填写。
      args：位置参数数组，可省略；与 kwargs 对应同一套推理参数，不重复填写。
    
    构造参数（data.init）：
      device_id：Optional[int]；可省略，默认 None。
    
    推理参数（data.kwargs）：
      latents：Any；必填。
      size：tuple[int, int]；必填。
      output：str | Path | None；可省略，默认 None。
      tiling：bool；可省略，默认 False。
    
    参数与结果说明：
    潜变量 + 出图尺寸 → ``{"image": PIL[, "output": 路径]}``。
    
    ``tiling=True`` 仅在显存确实不够时开(有分块接缝风险);独占整卡时无需。
    
    返回值：
      dict[str, Any]
      普通值直接返回；图像、数组和张量返回引擎域文件引用，可传给后续引擎还原。
    
    执行约定：
      本域内串行完成加载、推理和资源释放；失败返回 execution_failed。
      call_id 可选，用于业务调用去重与取消；不传时采用内核 message_id。
      job_id、attempt、step 为可选审计字段。模型依赖与权重在实际调用时检查。
    """

    HEAVY_INFERENCE = True
    ENV = 'hf5-media'

    VRAM_GB = 6.0             # 权重仅 1.3G,余量全留给解码激活(独占,故不开 tiling)

    def __init__(self, device_id: Optional[int] = None) -> None:
        super().__init__()
        if device_id is not None:
            self.device = f"cuda:{device_id}" if device_id >= 0 else "cpu"

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        import torch
        from diffusers import AutoencoderKLQwenImage21

        dev = str(device_id if device_id is not None else self.device)

        def _load():
            vae = AutoencoderKLQwenImage21.from_pretrained(
                str(model_dir()), subfolder="vae", torch_dtype=torch.bfloat16)
            return vae.to(dev).eval()

        def _fetch() -> None:
            from huggingface_hub import snapshot_download
            snapshot_download(REPO, local_dir=str(model_dir()), ignore_patterns=["assets/*", "*.md"])

        self.model = load_local_first(_load, fetch=_fetch, desc="Qwen-Image-2.1 VAE")
        self._model_source = f"{model_dir()}/vae(bf16)"
        logger.info("QwenImage21DecodeEngine: 就绪 独占=%s(不开 tiling,无接缝)", dev, extra={'layer': "ENGINES", 'component': "QwenImage21DecodeEngine"})

    def _infer_impl(self, latents: Any, size: tuple[int, int],  # type: ignore[override]
                    output: str | Path | None = None,
                    tiling: bool = False,
                    output_format: str | None = None) -> dict[str, Any]:
        """潜变量 + 出图尺寸 → ``{"image": PIL[, "output": 路径]}``。

        ``tiling=True`` 仅在显存确实不够时开(有分块接缝风险);独占整卡时无需。
        """
        import torch
        from diffusers.image_processor import VaeImageProcessor
        from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import QwenImage21Pipeline
        if self.model is None:
            raise RuntimeError("QwenImage21DecodeEngine 未加载(请在 with 上下文内调用)")

        vae = self.model
        if tiling:
            vae.enable_tiling()
        w, h = int(size[0]), int(size[1])
        scale = 2 ** len(vae.temperal_downsample)             # 官方 vae_scale_factor 同源
        proc = VaeImageProcessor(vae_scale_factor=scale * 2)

        t0 = time.monotonic()
        with torch.inference_mode():
            lat = QwenImage21Pipeline._unpack_latents(latents.to(vae.device), h, w, scale)
            lat = lat.to(vae.dtype)
            mean = (torch.tensor(vae.config.latents_mean)
                    .view(1, vae.config.z_dim, 1, 1, 1).to(lat.device, lat.dtype))
            std = (torch.tensor(vae.config.latents_std)
                   .view(1, vae.config.z_dim, 1, 1, 1).to(lat.device, lat.dtype))
            lat = lat * std + mean
            img = vae.decode(lat, return_dict=False)[0][:, :, 0]   # 末尾取时间维第 0 帧
            pil = proc.postprocess(img, output_type="pil")[0]

        res: dict[str, Any] = {"image": pil}
        if output:
            op = Path(output)
            op.parent.mkdir(parents=True, exist_ok=True)
            # 该 VAE 是**四通道**,解码产物 mode=RGBA;JPEG 不支持 alpha,直接存会
            # KeyError: 'RGBA'(实测踩过)。合成按官方约定走白底,见 _common.flatten_rgba。
            image_format = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG",
                            ".webp": "WEBP"}.get(op.suffix.lower(),
                                                (output_format or "PNG").upper())
            if image_format == "JPEG":
                flatten_rgba(pil).save(op, "JPEG", quality=95)
            else:
                pil.save(op, image_format)
            res["output"] = op
        logger.info("QwenImage21DecodeEngine: 解码 %dx%d tiling=%s 耗时=%.1fs%s", w, h, tiling, time.monotonic() - t0, f" → {Path(output).name}" if output else "", extra={'layer': "ENGINES", 'component': "QwenImage21DecodeEngine"})
        return res
