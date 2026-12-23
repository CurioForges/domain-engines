"""MiniMax H3 视频生成(带立体声音轨)。对外只用 [[VideoGenEngine]]:提示词(+ 首帧 / 尾帧)+ 画布 + 时长 → mp4 / wav / 无损末帧。

内部阶段引擎(各自独立子进程、跑完即退,h3 专属环境,见 ``environments/h3/<平台>/``):
- [[H3TextEncodeEngine]]      Qwen3-VL-32B int8 截断版(50 层),两卡按层切分
- [[H3KeyframeEncodeEngine]]  关键帧 VAE 编码(首帧 / 尾帧)
- [[H3ModulationEngine]]      AdaLN 调制表(AdaLN 13B 外置,预算后去噪阶段查表)
- [[H3DenoiseEngine]]         双卡序列并行 + 每卡磁盘分组卸载的完整去噪
- [[H3DecodeEngine]]          视频 + 音频解码,直接落盘
- [[H3LatentUpscaleEngine]]   潜空间 2× 超分(两遍法的中间一步;第二遍修整复用 H3DenoiseEngine)
设计与全部实测:``engines/docs/minimax-h3-video-engine.md``。
"""
from .decode import H3DecodeEngine
from .dit import H3DenoiseEngine, H3ModulationEngine
from .encode import H3KeyframeEncodeEngine, H3TextEncodeEngine
from .upscale import H3LatentUpscaleEngine
from .video_gen import VideoGenEngine

__all__ = ["VideoGenEngine", "H3TextEncodeEngine", "H3KeyframeEncodeEngine", "H3ModulationEngine",
           "H3DenoiseEngine", "H3DecodeEngine", "H3LatentUpscaleEngine"]
