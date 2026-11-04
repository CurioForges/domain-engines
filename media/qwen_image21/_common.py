"""Qwen-Image-2.1 三引擎的共享常量与口径对齐工具。

**口径对齐是这套拆分的唯一风险点**:三个引擎各自加载官方管线的一部分,但三者看到的
「条件图尺寸 / 出图尺寸 / latent 归一化参数」必须与官方 ``QwenImage21Pipeline.__call__``
内部逐字一致,否则轻则色偏、重则出噪声。故凡是能从官方代码取的常量与函数,一律**直接引用
官方实现**(``calculate_dimensions``、``vae.config.latents_mean/std``),不在此处抄数值。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ...base import models_dir

# 权重:全仓统一目录(config.toml models_dir),diffusers 仓布局,与 qwen2512 同构
SUBDIR = "qwen_image_2.1"
REPO = "Qwen/Qwen-Image-2.1"          # 本地缺失时兜底下载(未 gated)

# **一个旋钮管两头**,与官方 __call__ 一致:``output_resolution``(边长预算)经
# ``calculate_dimensions(res², 宽高比)`` 同时定出**条件图 resize 尺寸**与**出图尺寸**。
#
# 为什么倾向一致:transformer 的 RoPE 把每个图像块的空间坐标**以零为中心**铺开
# (``transformer_qwenimage21.py`` 的 pos_embed:``range(-(h - h//2), h//2)``),条件块与
# 目标块只在 frame 轴上分开、共用同一套空间坐标系。两块 latent 网格同尺寸时,条件图的 (i,j)
# 与目标图的 (i,j) 拿到完全相同的位置编码,空间对应零偏移。
#
# 但**一致不是硬要求**——已被实测推翻:2K 编辑(出图 3.69MP、条件图只给 1.75MP,网格明显
# 不一致)跑出约 60 处中文标注**零错字**;反过来,网格一致的 1024 档封面却渲出过错字。
# 不一致带来的位置空间缩放模型能吃下去,把它写成硬约束是过度推论。
COND_RESOLUTION_MAX = 1328   # 条件图档位上限:实际取 min(output_resolution, 本值)
#
# **条件图为何封顶**:抬到 2K 时若让条件图跟着一致,序列里 14400 个 token 是目标图、另外
# 14400 个是条件图,实测两卡峰值 15.09G/15.45G 顶满 32G 后失败;退到 1328 档(条件 6820
# token)才跑通,峰值降到 14.80G/13.91G。且生产源封面实测清一色 1280×720,1328 档已是上采样。
#
# 条件图本身的代价很小:固定出图 1376×768 时 0.26MP→1.06MP(条件 token 1008→4128)去噪只从
# 200.8s 涨到 209.0s(+4%)——官方开了 KV cache(`use_kv_cache=True` + `causal_condition`),
# 条件 token 的 K/V 只在第 0 步预填一次,之后每步只重算目标图的 token。

# 出图边长预算。档位怎么选(实测):
#   1024 → 16:9 得 1376×768(1.06MP)。封面够用;但密集小字扛不住——城堡图板测试里错字多处,
#          且提示词要求的三个「局部放大详图」卡片**全空**,线稿与 12 条引线标注整块丢失。319.6s。
#   1328 → 16:9 得 1760×992(1.75MP)。图板标注基本全对、三个详图卡片全部画出。412.8s(+29%)。
#   1920 → 16:9 得 2560×1440(3.69MP)。2K 编辑实测约 60 处标注零错字。去噪 980.7s。
# 故:封面场景用默认 1024;信息图/图板类由调用方显式抬高。
OUTPUT_RESOLUTION = 1024

# ⚠ **字形正确性不由这里的任何一个参数决定**,别指望调档位能治。实测(20+ 次)逐一排除了
# 条件图档位、出图档位、条件/目标网格一致、tokenizer、VAE、笔画数、词频、位置。
#
# 真正的触发条件是**两因素合取**:①条件图里有**已渲染的文字** ②提示词是短版。
# 二者同时满足时,专名(实测「星际公民」)会被渲成形近字(会/全/仝/企);去掉任一个即正常——
# 条件图裁掉文字条或先抹字 → 对;改用长版提示词 → 对;文生图(无条件图)→ 对。机制未知。
#
# **故封面本地化应拆两步**:先用编辑模式抹字得干净底,再以干净底为条件图排中文标题。
# 干净底整批共用(本引擎一次编码、逐画幅去噪),成本仅 +1 次去噪/批。
# 这一步的编排归**管线**(调两次本引擎),不塞进引擎内部。全部对照见 tmp/qwen21/FINDINGS.md。

# TE 分片预算:双卡均分。实测 1.06MP 条件图峰值 9.8G/卡、1.75MP 10.2G/卡,余量充裕。
# ⚠ 曾经"配比怎么调都 OOM"的结论是**错的**:真因是编码时漏了 torch.inference_mode(),
# 17G 模型的前向把整张激活图留在了显存里(同配置关梯度 9.8G,不关 15.2G 直接爆)。
# 配比从来不是瓶颈,详见 tmp/qwen21/FINDINGS.md。
TE_MAX_MEMORY = {0: "11GiB", 1: "11GiB"}

# transformer 分片预算(权重 13.2G)。**按长序列实测重调**:原先 {0:"6GiB", 1:"9GiB"}
# (18/21 层)是按短序列定的,想给卡 0 上的 VAE(1.3G)与执行设备激活让位;2K 长序列下
# 实测反过来——卡 1 两次都先撞墙(15.45G/16G),卡 0 只用到 12.88G、富余 3G:
# 层多的那张卡激活也多,让位让过头了。故改为让**卡 1 少拿权重**。
#
# 两个坑:
# ① accelerate 是**贪心按序填**,所以卡 0 的上限直接决定它拿多少层,卡 1 拿剩下的。
# ② 预算总和必须**明显大于**权重,不能刚好够:13.5GiB 对 13.2G 权重就已经太紧,
#    accelerate 规划不下就**静默溢到磁盘**,报 "had weights offloaded to the disk"(实测踩过)。
#    故卡 1 给足冗余,它实际只会拿走剩余部分。
TR_MAX_MEMORY = {0: "7.5GiB", 1: "8GiB"}

# 解码开 tiling 的像素门槛。解码是**单次大块激活**:2560×1440(3.69MP)实测一次要 3.96GiB
# 连续显存,加上过程中已占的 10.35G 超出 16G 卡 → 必须分块。1.75MP 实测不开 tiling 也稳
# (2.8s);两者之间的确切边界未测,故取 2.0MP 这个偏保守的值。
# 开 tiling 的代价是分块接缝(对满屏小字是实打实的风险),所以不能一律开,也不能一律不开。
# ⚠ 若设了 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,这里的 OOM 会以
# "CUDA driver error: device not ready" 的面目出现,看不出是显存问题(实测踩过)。
DECODE_TILING_MP = 2.0

# ── 加速 LoRA(Viggle turbo,6 步蒸馏)────────────────────────────────────────
# 官方 Lightning 没出 2.1 版;此为第三方 DMD 蒸馏,基座正是 Qwen-Image-2.1、支持编辑模式。
# 实测对基座 40 步加速 9.7×(封面 209s → 21.5s),2K 图板 804s → 147s,质量经判定合格。
#
# 下列参数**一条都不能减**(见其 README):6 步 + 这组 sigmas(原样传,不随分辨率变)
# + true_cfg_scale=1.0(不做 CFG,**负面提示词因此失效**)+ 必须换它自带的 scheduler
# (基座 shift_terminal=0.02 会毁掉最后一步)+ LoRA scale 1.0 + 不 fuse(合并进 bf16 有损)。
# **加步数没用**:低噪三节点是训练落点,动了每张图都明显变软;7 步也只是"marginally sharper"。
LORA_SUBDIR = "lora_viggle_turbo"
LORA_REPO = "Viggle/Qwen-Image-2.1-viggle-turbo"
LORA_FILE = "Qwen-Image-2.1-viggle-turbo-v0.2.1-6step-lora-r256.safetensors"
TURBO_STEPS = 6
TURBO_SIGMAS = [1.0, 0.9375, 0.875, 0.75, 0.5, 0.25]


def flatten_rgba(img: Any) -> Any:
    """RGBA → RGB,**按官方约定合成到白底**(不是丢弃 alpha)。

    该 VAE 是四通道,解码产物 mode=RGBA 且 alpha **并非全不透明**(实测封面底最低 249、
    密集线稿图板最低 185)。官方 ``_get_qwen_prompt_embeds`` 的注释写明该 checkpoint
    「was trained with the alpha composited over white」,故白底合成才是与训练一致的口径。

    两种做法的差距随内容变化:封面场景最大差 3/255(肉眼不可见),但大面积平涂 + 细线稿的
    图板最大差 55/255(个别像素可见)。故不能因为"封面看不出来"就一律丢弃。

    已是 RGB 则原样返回;JPEG 存不了 alpha,落盘前必经此函数。
    """
    if getattr(img, "mode", "RGB") != "RGBA":
        return img
    from PIL import Image
    white = Image.new("RGB", img.size, (255, 255, 255))
    white.paste(img, mask=img.getchannel("A"))
    return white


def lora_dir() -> Path:
    """加速 LoRA 目录(与基座同级)。"""
    return (models_dir() / SUBDIR / LORA_SUBDIR).resolve()


# 画幅 → 宽高比(真正的像素尺寸由 OUTPUT_RESOLUTION + 该比例经官方函数推出,不在此写死)
RATIOS: dict[str, float] = {
    "16:9": 16 / 9,
    "4:3": 4 / 3,
    "1:1": 1.0,
    "3:4": 3 / 4,
    "9:16": 9 / 16,
}

# 负面提示:沿用封面链实测有效的那套(见 cover_image/_common.py)。正向只写"要什么"。
NEG = ("乱码, 错别字, 多余文字, 文字模糊, 模糊, 低质量, "
       "文字重叠, 文字堆叠, 文字粘连, 笔画残缺, "
       "文字与背景同色, 文字融入背景看不清, 文字对比过低, "
       "文字被裁切, 文字贴边, 内容出画, 构图被裁切, "
       "主体大幅变色, 主体偏色, 主体颜色改变, "
       "过度装饰, 特效堆砌, 几何碎片")


def model_dir() -> Path:
    """本地权重目录(diffusers 仓)。"""
    return (models_dir() / SUBDIR / "base").resolve()


def target_size(ratio: str, output_resolution: int = OUTPUT_RESOLUTION) -> tuple[int, int]:
    """画幅 → (宽, 高)。**用官方 calculate_dimensions**,与管线内部同一函数,避免尺寸口径分叉。"""
    from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_dimensions

    aspect = RATIOS.get(ratio)
    if aspect is None:
        raise ValueError(f"未知画幅 {ratio!r},可选:{sorted(RATIOS)}")
    w, h, *_ = calculate_dimensions(output_resolution * output_resolution, aspect)
    return int(w), int(h)


def resize_conditions(images: list[Any], resolution: int = OUTPUT_RESOLUTION) -> list[Any]:
    """条件图按**官方 __call__ 的口径**预 resize(calculate_dimensions(res², 各自宽高比))。

    ``resolution`` 必须与出图用的是**同一个** ``output_resolution``——理由见上方常量注释
    (RoPE 空间坐标以零为中心,两块网格同尺寸才零偏移对齐)。

    为何要在引擎外先做一次:文本编码引擎与去噪引擎分处两个进程,各自看到的条件图必须是
    **同一份像素**——编码看到的是 A、去噪 VAE 编码看到的是 B 的话,文字条件与图像条件对不上。
    去噪引擎内部 __call__ 会再 resize 一次,此时已是目标尺寸,幂等无损(``calculate_dimensions``
    把边长都取整到 32 的倍数,对已是目标尺寸的图再算一次得同一结果,实测幂等)。

    **先转 RGBA 再 resize**,与官方 ``__call__`` 第 1 步逐字一致:官方靠 alpha 通道区分两条路——
    视觉编码器拿的是把 alpha 合成到白底的副本,VAE 读的仍是四通道原件。提前 ``convert("RGB")``
    会把 alpha 直接丢掉(PIL 不做合成),两条路一起偏。
    """
    from diffusers.image_processor import VaeImageProcessor
    from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_dimensions

    proc = VaeImageProcessor()
    out: list[Any] = []
    for img in images:
        rgba = img if getattr(img, "mode", None) == "RGBA" else img.convert("RGBA")
        w, h, *_ = calculate_dimensions(resolution * resolution,
                                        rgba.size[0] / rgba.size[1])
        out.append(proc.resize(rgba, height=int(h), width=int(w)))
    return out
