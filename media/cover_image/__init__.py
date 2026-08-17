"""封面图像生成(拆分式):文本编码 + 扩散两独立引擎,CoverEngine 顺序编排。

为何拆:Qwen-Image-Edit 的文本编码器(Qwen2.5-VL-7B)与扩散 transformer 若同引擎同卡共存,
16G 卡装不下 bf16 全精度 TE → 被迫 8bit 量化 → 中文字形条件失真、乱码。拆成两引擎后各自
**独占整卡、永不共存**(引擎=GPU 模型生命周期单元,子进程隔离、退出即回收):
- [[QwenImageTextEncodeEngine]] 单独跑 → bf16 全精度 TE 装得下 → 文字干净;
- [[FireRedDiffuseEngine]] 编码引擎退出后再上 transformer。
与 S03 顺序调 LangId→Whisper→SingingDetect 同构。
"""
from .text_encode import QwenImageTextEncodeEngine
from .diffuse import FireRedDiffuseEngine

__all__ = ["QwenImageTextEncodeEngine", "FireRedDiffuseEngine"]
