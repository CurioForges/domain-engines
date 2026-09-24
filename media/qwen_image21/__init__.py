"""Qwen-Image-2.1 图片生成/编辑(三阶段拆分)。

对外只用 [[ImageGenEngine]]:提示词 + 参考图列表 + 画幅列表 → 每画幅一张图;
**文生图/编辑由官方管线按 ``image is not None`` 自动切**,调用方不选模式。

内部三个重引擎各自独占显存(拆分理由见各自文档串):
- [[QwenImage21TextEncodeEngine]] Qwen3-VL bf16 **17G > 单卡**,跨双卡分片 → embeds
- [[QwenImage21DenoiseEngine]]    transformer **13.2G 同样跨双卡**、VAE 钉 cuda:0,
  ``output_type="latent"`` 出潜变量(不解码)
- [[QwenImage21DecodeEngine]]     只载 VAE,独占整卡解码 → 不必开 tiling、无分块接缝

⚠ 前两个引擎是**模型并行**的,基类 ``_get_best_device()`` 的"挑一张卡"语义对它们不成立,
现由各自 ``__init__`` 显式忽略 ``device_id`` 并记日志。基类补上多卡声明后应收归基类表达。

⚠ **依赖未就绪**:2.1 需 ``transformers>=5.17`` + ``diffusers``(含 QwenImage21Pipeline,0.40 正式版
尚无,须 git main)。主 venv 现为 transformers 4.52 / diffusers 0.39,**本包在主环境跑不起来**;
升级涉及 transformers 大版本跨越(Whisper/LangId/wespeaker/pyannote/IndexTTS/BEATs 全在这条链上),
未经确认不动。隔离验证环境见 ``tmp/qwen21/``。
"""
from .decode import QwenImage21DecodeEngine
from .denoise import QwenImage21DenoiseEngine
from .image_gen import ImageGenEngine
from .text_encode import QwenImage21TextEncodeEngine

__all__ = ["ImageGenEngine", "QwenImage21TextEncodeEngine",
           "QwenImage21DenoiseEngine", "QwenImage21DecodeEngine"]
