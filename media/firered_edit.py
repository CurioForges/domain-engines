"""FireRedEditEngine:FireRed-Image-Edit-1.1 指令编辑引擎(封面就地本地化)。
(自 src/engines/firered_edit_engine.py 移植,业务逻辑零改动,仅换 logger/base import、layer 归一 ENGINES。)

按**明确指令**把封面里的英文换成中文、保留原设计(版式/配色/主体/角标)。复用
Qwen-Image-Edit-2511 基座(vae/text_encoder,与 FireRed 自带件 sha256 逐字节一致)+ FireRed
**Q4_K_M GGUF** transformer + **Lightning** LoRA(仅8步加速,省显存)。

双卡(2×16G):transformer(GGUF,~13G)→ cuda:1;text_encoder(8bit)+ vae → cuda:0;跨卡 forward 桥接。
推理:cfg=2 + 负面提示 + Lightning 8 步(~163s/比例);**必须给明确译文**(通用"改成中文"会乱码,见 docs/cover-localization.md)。

权重需预先经镜像下到 checkpoints/hf_cache/firered/(直连 HF 大文件会卡,用 hf-mirror.com + wget -c)。
依赖:diffusers(QwenImageEditPlusPipeline + GGUF)+ gguf + bitsandbytes + peft;需 2 张 ≥16G CUDA 卡。
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Optional

from ..base import BaseModel, models_dir
from ... import logger


class FireRedEditEngine(BaseModel):
    """FireRed-Image-Edit-1.1 指令编辑:按明确指令就地把封面英文换中文、保设计。双卡 Q4 GGUF + Covercraft。"""
    HEAVY_INFERENCE = True   # 载权重上 GPU:仅管线上下文可用(base 闸 + 纪律测试对拍)
    VRAM_GB = 20.0           # transformer Q4 GGUF(~13G)+ text_encoder 8bit + vae:单实例峰值跨双卡合计
                             # > 单卡 16G → 模型并行·自管双卡,map_concurrent 拒绝并发(仅单实例 infer)

    _BASE_REPO = "Qwen/Qwen-Image-Edit-2511"          # 复用基座(vae/text_encoder/tokenizer/processor/scheduler)
    _CFG_REPO = "FireRedTeam/FireRed-Image-Edit-1.1"  # 仅取 transformer/config.json(与 GGUF 匹配)
    _GGUF_FILE = "FireRed-Image-Edit-1.1-Q4_K_M.gguf"
    _LIGHT_FILE = "FireRed-Image-Edit-1.0-Lightning-8steps-v1.1.safetensors"  # 8步加速(仅此一个 LoRA,省显存)

    _DIT_DEVICE = "cuda:1"        # transformer(GGUF)
    _TE_DEVICE = "cuda:0"         # text_encoder(8bit)+ vae
    _STEPS = 8                    # Lightning 8 步(配 cfg=2,文字干净;~163s/比例)
    _CFG = 2.0                    # 中等引导 + 负面:生产实测 cfg=2 更稳(cfg=4 偏硬),配 8 步 Lightning
    _NEG = ("乱码, 错别字, 多余文字, 文字模糊, 模糊, 低质量, "
            "文字重叠, 文字堆叠, 文字粘连, 笔画残缺, "
            "文字与背景同色, 文字融入背景看不清, 文字对比过低, "
            "文字被裁切, 文字贴边, 内容出画, 构图被裁切, "
            "主体大幅变色, 主体偏色, 主体颜色改变, "
            "过度装饰, 特效堆砌, 几何碎片")   # 否定项集中在此;正向只写肯定描述

    def __init__(self) -> None:
        super().__init__()
        self.device = self._DIT_DEVICE   # 固定,本引擎自管双卡

    @staticmethod
    def _local_dir() -> Path:
        return (models_dir() / "hf_cache" / "firered").resolve()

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
            return type(x)(FireRedEditEngine._move(v, dev) for v in x)
        if isinstance(x, dict):
            for k in list(x.keys()):
                x[k] = FireRedEditEngine._move(x[k], dev)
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
        from transformers import BitsAndBytesConfig as HFBnB, Qwen2_5_VLForConditionalGeneration

        d = self._local_dir()
        gguf, light = d / self._GGUF_FILE, d / self._LIGHT_FILE
        _zoo = "FireRedTeam/FireRed-Image-Edit-LoRA-Zoo"
        _gguf_repo = "vantagewithai/FireRed-Image-Edit-1.1-GGUF"
        for f, repo in ((gguf, _gguf_repo), (light, _zoo)):
            if not f.exists():
                raise FileNotFoundError(
                    f"FireRed 权重缺失: {f}\n请经镜像下载(直连 HF 大文件会卡):\n"
                    f"  mkdir -p {d}\n"
                    f"  wget -c -O {f} https://hf-mirror.com/{repo}/resolve/main/{f.name}")

        base = snapshot_download(self._BASE_REPO)        # 已缓存则秒回
        cfg_dir = os.path.dirname(hf_hub_download(self._CFG_REPO, "transformer/config.json"))

        transformer = QwenImageTransformer2DModel.from_single_file(
            str(gguf), quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
            config=cfg_dir, torch_dtype=torch.bfloat16)
        text_encoder = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            base, subfolder="text_encoder", quantization_config=HFBnB(load_in_8bit=True),
            torch_dtype=torch.bfloat16, device_map={"": self._TE_DEVICE})
        pipe = QwenImageEditPlusPipeline.from_pretrained(
            base, transformer=transformer, text_encoder=text_encoder, torch_dtype=torch.bfloat16)
        transformer.to(self._DIT_DEVICE)
        pipe.vae.to(self._TE_DEVICE)
        pipe.vae.enable_slicing()       # 720p 无需 tiling

        pipe.load_lora_weights(str(d), weight_name=self._LIGHT_FILE, adapter_name="light")
        pipe.set_adapters(["light"], adapter_weights=[1.0])
        pipe.transformer.to(self._DIT_DEVICE)   # LoRA 新增参数拉到与 GGUF 同卡(避免跨卡 device-not-ready)

        _dev = torch.device(self._DIT_DEVICE)
        pipe.__class__ = type(pipe.__class__.__name__, (pipe.__class__,),
                              {"_execution_device": property(lambda _s: _dev)})
        self._wrap(pipe.text_encoder, "forward", self._TE_DEVICE, out=self._DIT_DEVICE)
        self._wrap(pipe.transformer, "forward", self._DIT_DEVICE)
        self._wrap(pipe.vae, "encode", self._TE_DEVICE, out=self._DIT_DEVICE)
        self._wrap(pipe.vae, "decode", self._TE_DEVICE, out=self._DIT_DEVICE)
        pipe.set_progress_bar_config(disable=True)
        self.model = pipe
        # 模型已上卡:回收加载残留 CPU 内存
        del transformer, text_encoder
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        try:
            import ctypes
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass
        logger.info("FireRedEditEngine: 就绪 DiT=%s TE/VAE=%s LoRA=Lightning cfg=%.1f 步=%d",
                    self._DIT_DEVICE, self._TE_DEVICE, self._CFG, self._STEPS,
                    layer="ENGINES", component="FireRedEditEngine")

    def _infer_impl(  # type: ignore[override]
        self,
        input_data: Any,
        output: str | Path | None = None,
        instruction: str = "",
        size: tuple[int, int] = (1280, 720),
        steps: Optional[int] = None,
        cfg: Optional[float] = None,
        seed: int = 0,
    ) -> dict[str, Any]:
        """按 instruction 编辑一张图 → {"image": PIL[, "output": 路径]}。

        input_data:图片路径或 PIL.Image;instruction:明确编辑指令(必填);size:输出尺寸;
        steps/cfg:覆盖默认(默认 8 步、cfg=2,cfg>1 时启用负面提示);seed:随机种(乱码重试时换种)。
        每次调用都用全新 generator(同 seed 即确定),各次推理相互独立、无状态残留。
        """
        import torch
        from PIL import Image
        if self.model is None:
            raise RuntimeError("FireRedEditEngine 未加载(请在 with 上下文内调用)")
        if not str(instruction).strip():
            raise ValueError("instruction 为空:FireRed 需明确编辑指令(通用'改成中文'会乱码)")

        src = input_data if isinstance(input_data, Image.Image) else Image.open(Path(input_data))
        src = src.convert("RGB")
        w, h = size
        scfg = self._CFG if cfg is None else float(cfg)
        ssteps = self._STEPS if steps is None else int(steps)
        kw: dict[str, Any] = {"negative_prompt": self._NEG} if scfg > 1 else {}

        t0 = time.monotonic()
        with torch.inference_mode():
            res = self.model(
                image=[src], prompt=instruction, width=int(w), height=int(h),
                num_inference_steps=ssteps, true_cfg_scale=scfg,
                generator=torch.Generator(device="cpu").manual_seed(int(seed)), **kw)
        out_img = res.images[0]
        result: dict[str, Any] = {"image": out_img}
        if output:
            out_path = Path(output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_img.save(out_path, "JPEG", quality=95) if out_path.suffix.lower() in (".jpg", ".jpeg") \
                else out_img.save(out_path)
            result["output"] = out_path
        logger.info("FireRedEditEngine: 编辑完成 %dx%d 步=%d cfg=%.1f 耗时=%.1fs%s",
                    w, h, ssteps, scfg, time.monotonic() - t0,
                    f" → {Path(output).name}" if output else "",
                    layer="ENGINES", component="FireRedEditEngine")
        return result
