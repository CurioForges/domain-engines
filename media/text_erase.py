"""TextEraseEngine:封面文字抹除引擎(FLUX.1-Kontext-dev + Nunchaku SVDQuant INT4)。

上下文编辑模型"看着原图"把画面里的文字抹掉、续画背景,得到干净底(供下游排中文标题)。
选型见 docs/cover-localization.md:Kontext 抹字忠实(不像 Z-Image blend 幻觉、不像 FireRed
搅乱码);Nunchaku INT4 是 Ada 原生快内核(比 bnb nf4 快 ~2×,8 步 ~26s、4 步 ~14s)。

独立 flux-nunchaku 环境使用与 Torch 匹配的官方 CUDA wheel，
配套 Transformers/Diffusers 不受其他语音或图像引擎的版本约束。

双卡(2×16G,照 FireRedEditEngine):transformer(int4,极省)→ cuda:0;text_encoder(CLIP)
+ text_encoder_2(T5)+ vae → cuda:1;跨卡 forward 桥接。

权重(经 HF 缓存 checkpoints/hf_cache/,基类 _ensure_model_cache_env 已导环境):
  · 基座 black-forest-labs/FLUX.1-Kontext-dev(vae/text_encoder/scheduler,gated,需先接受许可)
  · int4 transformer nunchaku-ai/nunchaku-flux.1-kontext-dev(svdq-int4_r32,Ada 用 int4 非 fp4)
依赖:diffusers(FluxKontextPipeline)+ nunchaku;需 2 张 ≥16G CUDA 卡(sm_75+,int4 内核)。
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Optional

from ..base import BaseModel, load_local_first
logger = logging.getLogger(__name__)


class TextEraseEngine(BaseModel):
    """封面文字抹除:Kontext 上下文编辑抹字 + 背景续画 → 干净底。双卡 int4。
    
    接口地址：engines.TextEraseEngine
    
    输入（data 为 JSON 对象）：
      init：构造参数对象，可省略。
      kwargs：推理参数对象，按下方参数填写。
      args：位置参数数组，可省略；与 kwargs 对应同一套推理参数，不重复填写。
    
    构造参数（data.init）：
      无额外参数。
    
    推理参数（data.kwargs）：
      input_data：Any；必填。
      output：str | Path | None；可省略，默认 None。
      prompt：Optional[str]；可省略，默认 None。
      size：Optional[tuple[int, int]]；可省略，默认 None。
      steps：Optional[int]；可省略，默认 None。
      seed：int；可省略，默认 0。
    
    参数与结果说明：
    抹除画面文字 → {"image": PIL[, "output": 路径]}。
    
    input_data:图片路径或 PIL.Image;prompt:覆盖默认抹字指令;size:输出尺寸(默认=原图尺寸);
    steps:覆盖默认步数(默认 8);seed:随机种。每次调用全新 generator,各次推理相互独立。
    
    返回值：
      dict[str, Any]
      普通值直接返回；图像、数组和张量返回引擎域文件引用，可传给后续引擎还原。
    
    执行约定：
      本域内串行完成加载、推理和资源释放；失败返回 execution_failed。
      call_id 可选，用于业务调用去重与取消；不传时采用内核 message_id。
      job_id、attempt、step 为可选审计字段。模型依赖与权重在实际调用时检查。
    """

    MODEL_PARALLEL = True
    ENV = 'flux-nunchaku'
    HEAVY_INFERENCE = True   # 载权重上 GPU:仅管线上下文可用(base 闸 + 纪律测试对拍)
    VRAM_GB = 20.0           # int4 transformer(cuda:0)+ T5/CLIP/vae(cuda:1):单实例峰值跨双卡合计
                             # > 单卡 16G → 模型并行·自管双卡,map_concurrent 拒绝并发(仅单实例 infer)

    _BASE_REPO = "black-forest-labs/FLUX.1-Kontext-dev"          # 基座:vae/text_encoder/scheduler
    _INT4_REPO = "nunchaku-ai/nunchaku-flux.1-kontext-dev"       # int4 transformer(SVDQuant)
    _INT4_FILE = "svdq-int4_r32-flux.1-kontext-dev.safetensors"  # Ada 用 int4(fp4 是 Blackwell)

    _DIT_DEVICE = "cuda:0"        # transformer(int4)
    _TE_DEVICE = "cuda:1"         # text_encoder + text_encoder_2 + vae
    _STEPS = 8                    # Kontext dev:8 步抹字已干净(4 步亦可,8 步稳)
    _CFG = 2.5                    # guidance_scale
    _ERASE_PROMPT = ("Remove all text, letters and captions from the image; "
                     "keep everything else unchanged.")

    def __init__(self) -> None:
        super().__init__()
        self.device = self._DIT_DEVICE   # 固定,本引擎自管双卡

    # ── 跨卡搬运(照 FireRedEditEngine)────────────────────────────────────────
    @staticmethod
    def _move(x: Any, dev: Optional[str]) -> Any:
        """把嵌套结构里的张量搬到 dev(含 ModelOutput dict + VAE 高斯分布对象)。"""
        import torch
        from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
        if dev is None or x is None:
            return x
        if torch.is_tensor(x):
            return x.to(dev)
        if isinstance(x, DiagonalGaussianDistribution):
            for attr in ("parameters", "mean", "logvar", "std", "var"):
                v = getattr(x, attr, None)
                if torch.is_tensor(v):
                    setattr(x, attr, v.to(dev))
            return x
        if isinstance(x, (list, tuple)):
            return type(x)(TextEraseEngine._move(v, dev) for v in x)
        if isinstance(x, dict):   # 含 ModelOutput(dict 子类):原地改、保留类型与 .pooler_output 等属性
            for k in list(x.keys()):
                x[k] = TextEraseEngine._move(x[k], dev)
            return x
        return x

    def _wrap(self, module: Any, attr: str, in_dev: str, out: Optional[str] = None) -> None:
        orig = getattr(module, attr)

        def w(*a: Any, **k: Any):
            r = orig(*self._move(a, in_dev), **self._move(k, in_dev))
            return self._move(r, out) if out else r

        setattr(module, attr, w)

    # ── 加载 ──────────────────────────────────────────────────────────────────
    def _load_impl(self, device_id: Optional[str] = None) -> None:
        import gc

        import torch
        from huggingface_hub import hf_hub_download, snapshot_download
        from diffusers import FluxKontextPipeline
        from nunchaku import NunchakuFluxTransformer2dModel

        def _load():
            base = snapshot_download(self._BASE_REPO)
            ckpt = hf_hub_download(self._INT4_REPO, self._INT4_FILE)
            return FluxKontextPipeline.from_pretrained(
                base, transformer=NunchakuFluxTransformer2dModel.from_pretrained(ckpt),
                torch_dtype=torch.bfloat16)

        # 本地优先:缓存齐则离线直载(不碰 gated 授权);缺/残才联网补——**基座 gated**,兜底下载需
        # HUGGINGFACE_TOKEN 且已在 HF 接受 FLUX.1-Kontext-dev 许可,否则 401(报错链上原因)。
        pipe = load_local_first(
            _load, desc=f"FLUX Kontext 抹字({self._BASE_REPO} gated + {self._INT4_REPO}/{self._INT4_FILE})")

        pipe.transformer.to(self._DIT_DEVICE)                       # int4 → cuda:0
        pipe.text_encoder.to(self._TE_DEVICE)                       # CLIP → cuda:1
        pipe.text_encoder_2.to(self._TE_DEVICE)                     # T5 → cuda:1
        pipe.vae.to(self._TE_DEVICE)                                # VAE → cuda:1

        _dev = torch.device(self._DIT_DEVICE)
        pipe.__class__ = type(pipe.__class__.__name__, (pipe.__class__,),
                              {"_execution_device": property(lambda _s: _dev)})
        self._wrap(pipe.text_encoder, "forward", self._TE_DEVICE, out=self._DIT_DEVICE)
        self._wrap(pipe.text_encoder_2, "forward", self._TE_DEVICE, out=self._DIT_DEVICE)
        self._wrap(pipe.vae, "encode", self._TE_DEVICE, out=self._DIT_DEVICE)
        self._wrap(pipe.vae, "decode", self._TE_DEVICE, out=self._DIT_DEVICE)
        pipe.set_progress_bar_config(disable=True)

        self.model = pipe
        self._model_source = f"{self._BASE_REPO} + {self._INT4_FILE}"
        # 权重已上卡:回收加载残留 CPU 内存
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        try:
            import ctypes
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:  # noqa: BLE001
            pass
        logger.info("TextEraseEngine: 就绪 DiT=%s TE/VAE=%s 步=%d cfg=%.1f", self._DIT_DEVICE, self._TE_DEVICE, self._STEPS, self._CFG, extra={'layer': "ENGINES", 'component': "TextEraseEngine"})

    # ── 推理(图必需)───────────────────────────────────────────────────────────
    def _infer_impl(  # type: ignore[override]
        self,
        input_data: Any,
        output: str | Path | None = None,
        output_format: Optional[str] = None,
        prompt: Optional[str] = None,
        size: Optional[tuple[int, int]] = None,
        steps: Optional[int] = None,
        seed: int = 0,
    ) -> dict[str, Any]:
        """抹除画面文字 → {"image": PIL[, "output": 路径]}。

        input_data:图片路径或 PIL.Image;prompt:覆盖默认抹字指令;size:输出尺寸(默认=原图尺寸);
        steps:覆盖默认步数(默认 8);seed:随机种。每次调用全新 generator,各次推理相互独立。
        """
        import torch
        from PIL import Image
        if self.model is None:
            raise RuntimeError("TextEraseEngine 未加载(请在 with 上下文内调用)")

        src = input_data if isinstance(input_data, Image.Image) else Image.open(Path(input_data))
        src = src.convert("RGB")
        out_size = size or src.size                     # 默认还原到原图尺寸
        ssteps = self._STEPS if steps is None else int(steps)
        instr = (prompt or self._ERASE_PROMPT).strip()

        t0 = time.monotonic()
        with torch.inference_mode():
            res = self.model(
                image=src, prompt=instr,
                width=src.width, height=src.height,
                num_inference_steps=ssteps, guidance_scale=self._CFG,
                generator=torch.Generator(device="cpu").manual_seed(int(seed)))
        img = res.images[0]
        if img.size != tuple(out_size):
            img = img.resize(tuple(out_size), Image.Resampling.LANCZOS)

        result: dict[str, Any] = {"image": img}
        if output:
            out_path = Path(output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            image_format = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".webp": "WEBP"}.get(
                out_path.suffix.lower(), (output_format or "JPEG").upper())
            img.save(out_path, image_format, quality=95)
            result["output"] = out_path
        logger.info("TextEraseEngine: 抹字完成 %dx%d 步=%d 耗时=%.1fs%s", out_size[0], out_size[1], ssteps, time.monotonic() - t0, f" → {Path(output).name}" if output else "", extra={'layer': "ENGINES", 'component': "TextEraseEngine"})
        return result
