"""封面图像两引擎的共享常量与路径(repo / GGUF / Lightning / 负面提示 / 权重目录)。"""
from __future__ import annotations

from pathlib import Path

from ...base import models_dir

BASE_REPO = "Qwen/Qwen-Image-Edit-2511"          # 基座:text_encoder/processor(编码引擎)+ vae/scheduler(扩散引擎)
CFG_REPO = "FireRedTeam/FireRed-Image-Edit-1.1"  # 仅取 transformer/config.json(与 GGUF 匹配)
GGUF_FILE = "FireRed-Image-Edit-1.1-Q4_K_M.gguf"   # Q4(~13G,单卡)。Q5+ 跨卡待解:GGUF+device_map 在 diffusers 0.38 落 CPU
LIGHT_FILE = "FireRed-Image-Edit-1.0-Lightning-8steps-v1.1.safetensors"
GGUF_REPO = "vantagewithai/FireRed-Image-Edit-1.1-GGUF"
LORA_ZOO = "FireRedTeam/FireRed-Image-Edit-LoRA-Zoo"

# 负面提示(扩散引擎用;正向只写肯定,否定项集中在此)
NEG = ("乱码, 错别字, 多余文字, 文字模糊, 模糊, 低质量, "
       "文字重叠, 文字堆叠, 文字粘连, 笔画残缺, "
       "文字与背景同色, 文字融入背景看不清, 文字对比过低, "
       "文字被裁切, 文字贴边, 内容出画, 构图被裁切, "
       "主体大幅变色, 主体偏色, 主体颜色改变, "
       "过度装饰, 特效堆砌, 几何碎片")


def firered_dir() -> Path:
    """FireRed GGUF/Lightning 本地目录(经镜像预下,直连 HF 大文件会卡)。"""
    return (models_dir() / "hf_cache" / "firered").resolve()
