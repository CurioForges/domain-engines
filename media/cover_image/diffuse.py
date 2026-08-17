"""FireRedDiffuseEngine:FireRed-Image-Edit 扩散(transformer GGUF + vae + Lightning),**不含文本编码器**。

吃 [[QwenImageTextEncodeEngine]] 产的 embeds(bf16 全精度文字条件)+ 原封面图 → 成品图。因不载
TE,transformer(Q4 GGUF ~13G→cuda:1)+ vae(cuda:0)独占显存宽裕;跨卡 forward 经 _wrap 桥接。

跨卡上更高精度档(Q5/Q8)待解:GGUF 在 diffusers 0.38 **不支持多卡 device_map**(落 CPU),官方
GGUF 显存管理是 ``enable_model_cpu_offload``(单卡)。用满 32G 需换 bnb 量化 + device_map(另议)。
默认 Lightning 8 步 + cfg=2;base_steps>0 走双采样。
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Optional

from ...base import BaseModel
from .... import logger
from ._common import (BASE_REPO, CFG_REPO, GGUF_FILE, GGUF_REPO, LIGHT_FILE,
                      LORA_ZOO, firered_dir)


class FireRedDiffuseEngine(BaseModel):
    """FireRed 扩散(GGUF transformer + vae + Lightning),吃 embeds 出图。仅管线上下文可用。"""

    HEAVY_INFERENCE = True
    VRAM_GB = 14.0            # transformer Q4 GGUF(~13G,cuda:1)+ vae(cuda:0);无 TE

    _DIT_DEVICE = "cuda:1"    # transformer
    _VAE_DEVICE = "cuda:0"    # vae(无 TE 共卡,宽裕)
    _STEPS = 8
    _CFG = 2.0

    def __init__(self) -> None:
        super().__init__()
        self.device = self._DIT_DEVICE

    @staticmethod
    def _move(x: Any, dev: Optional[str]) -> Any:
        import torch
        from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
        if dev is None or x is None:
            return x
        if torch.is_tensor(x):
            return x.to(dev)
        if isinstance(x, DiagonalGaussianDistribution):
            for a in ("parameters", "mean", "logvar", "std", "var"):
                v = getattr(x, a, None)
                if torch.is_tensor(v):
                    setattr(x, a, v.to(dev))
            return x
        if isinstance(x, (list, tuple)):
            return type(x)(FireRedDiffuseEngine._move(v, dev) for v in x)
        if isinstance(x, dict):
            for k in list(x.keys()):
                x[k] = FireRedDiffuseEngine._move(x[k], dev)
            return x
        return x

    def _wrap(self, module: Any, attr: str, in_dev: str, out: Optional[str] = None) -> None:
        orig = getattr(module, attr)

        def w(*a: Any, **k: Any):
            r = orig(*self._move(a, in_dev), **self._move(k, in_dev))
            return self._move(r, out) if out else r

        setattr(module, attr, w)

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        import torch
        from huggingface_hub import hf_hub_download, snapshot_download
        from diffusers import (GGUFQuantizationConfig, QwenImageEditPlusPipeline,
                               QwenImageTransformer2DModel)

        d = firered_dir()
        gguf, light = d / GGUF_FILE, d / LIGHT_FILE
        for f, repo in ((gguf, GGUF_REPO), (light, LORA_ZOO)):
            if not f.exists():
                raise FileNotFoundError(
                    f"FireRed 权重缺失: {f}\n请经镜像下载:\n  mkdir -p {d}\n"
                    f"  wget -c -O {f} https://hf-mirror.com/{repo}/resolve/main/{f.name}")

        base = snapshot_download(BASE_REPO)
        cfg_dir = os.path.dirname(hf_hub_download(CFG_REPO, "transformer/config.json"))
        transformer = QwenImageTransformer2DModel.from_single_file(
            str(gguf), quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
            config=cfg_dir, torch_dtype=torch.bfloat16)
        # 不载文本编码器(text_encoder=None):文字条件由编码引擎产 embeds 传入,此处跳过 VL。
        pipe = QwenImageEditPlusPipeline.from_pretrained(
            base, transformer=transformer, text_encoder=None, torch_dtype=torch.bfloat16)
        transformer.to(self._DIT_DEVICE)
        pipe.vae.to(self._VAE_DEVICE)
        pipe.vae.enable_slicing()

        pipe.load_lora_weights(str(d), weight_name=LIGHT_FILE, adapter_name="light")
        pipe.set_adapters(["light"], adapter_weights=[1.0])
        pipe.transformer.to(self._DIT_DEVICE)

        _dev = torch.device(self._DIT_DEVICE)
        pipe.__class__ = type(pipe.__class__.__name__, (pipe.__class__,),
                              {"_execution_device": property(lambda _s: _dev)})
        self._wrap(pipe.transformer, "forward", self._DIT_DEVICE)
        self._wrap(pipe.vae, "encode", self._VAE_DEVICE, out=self._DIT_DEVICE)
        self._wrap(pipe.vae, "decode", self._VAE_DEVICE, out=self._DIT_DEVICE)
        pipe.set_progress_bar_config(disable=True)
        self.model = pipe
        self._model_source = str(gguf)

        del transformer
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("FireRedDiffuseEngine: 就绪 DiT=%s VAE=%s(无 TE)cfg=%.1f 步=%d",
                    self._DIT_DEVICE, self._VAE_DEVICE, self._CFG, self._STEPS,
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
        base_steps: int = 0,
    ) -> dict[str, Any]:
        """embeds(编码引擎产)+ 原图 → 成品图 {"image": PIL[, "output": 路径]}。
        base_steps>0 双采样(前段基座保字、后段 Lightning 提速);=0 全程 Lightning。"""
        import torch
        from PIL import Image
        if self.model is None:
            raise RuntimeError("FireRedDiffuseEngine 未加载(请在 with 上下文内调用)")

        src = image if isinstance(image, Image.Image) else Image.open(Path(image))
        src = src.convert("RGB")
        w, h = size
        scfg = self._CFG if cfg is None else float(cfg)
        ssteps = self._STEPS if steps is None else int(steps)
        dit = self._DIT_DEVICE
        kw: dict[str, Any] = {
            "prompt_embeds": prompt_embeds.to(dit),
            "prompt_embeds_mask": prompt_embeds_mask.to(dit) if prompt_embeds_mask is not None else None,
        }
        if scfg > 1 and negative_prompt_embeds is not None:
            kw["negative_prompt_embeds"] = negative_prompt_embeds.to(dit)
            kw["negative_prompt_embeds_mask"] = (negative_prompt_embeds_mask.to(dit)
                                                 if negative_prompt_embeds_mask is not None else None)

        bs = max(0, int(base_steps))
        dual = 0 < bs < ssteps
        pure_base = bs >= ssteps and bs > 0
        if dual or pure_base:
            self.model.disable_lora()
        if dual:
            def _switch(pipe, i, t, cbkw):
                if i + 1 == bs:
                    pipe.enable_lora()
                return cbkw
            kw["callback_on_step_end"] = _switch

        t0 = time.monotonic()
        try:
            with torch.inference_mode():
                res = self.model(
                    image=[src], width=int(w), height=int(h),
                    num_inference_steps=ssteps, true_cfg_scale=scfg,
                    generator=torch.Generator(device="cpu").manual_seed(int(seed)), **kw)
        finally:
            self.model.enable_lora()

        out_img = res.images[0]
        result: dict[str, Any] = {"image": out_img}
        if output:
            op = Path(output)
            op.parent.mkdir(parents=True, exist_ok=True)
            out_img.save(op, "JPEG", quality=95) if op.suffix.lower() in (".jpg", ".jpeg") \
                else out_img.save(op)
            result["output"] = op
        mode = f"双采样(基座{bs}+L{ssteps - bs})" if dual else ("纯基座" if pure_base else "Lightning")
        logger.info("FireRedDiffuseEngine: 出图 %dx%d 步=%d cfg=%.1f %s 耗时=%.1fs%s",
                    w, h, ssteps, scfg, mode, time.monotonic() - t0,
                    f" → {Path(output).name}" if output else "",
                    layer="ENGINES", component="FireRedDiffuseEngine")
        return result
