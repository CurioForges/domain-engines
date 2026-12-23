"""MiniMax H3 视频引擎的共享常量:权重位置与校验、容量上限、官方提示词对齐指令。

设计全文:``engines/docs/minimax-h3-video-engine.md``(§10 为去噪阶段定稿方案)。

权重(共享 ``models_dir()/minimax_h3/``,生产与开发同一份):
  comfy/  Comfy-Org/MiniMax-H3 的 int8_convrot 权重(DiT 非剪枝版、编码器 50 层版)与 8 步加速 LoRA
  base/   MiniMaxAI/MiniMax-H3(rev 42ed227e)官方 diffusers 仓:视频/音频 VAE + 分词器/处理器/调度器/各组件 config
缺失时从 ModelScope 镜像多连接下载并按 HF 记录的 sha256 校验(本机到 HF 约 1MB/s/连接且间歇超时)。
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from ...base import models_dir

SUBDIR = "minimax_h3"
MS_COMFY = "https://www.modelscope.cn/models/Comfy-Org/MiniMax-H3/resolve/master"
MS_BASE = "https://www.modelscope.cn/models/MiniMax/MiniMax-H3/resolve/master"

# (仓内路径, 字节数, sha256)——由已核对的清单与盘上实际文件生成,不手写:sha256 取自 HF LFS 记录,ModelScope 镜像逐一核对一致
COMFY_FILES = {
    "dit": ("diffusion_models/minimax_h3_fl2va_int8_convrot.safetensors",
            34038892334, "7ad4c73e6e378b822ffd1629f27f632d3787d95f5e468e3af958f98c58df96a5"),
    "te": ("text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
           27141342152, "bc2ced0fbea64757fa9acddccfc0b3f4819d1dcf1da6c124d690d368be283923"),
    "lora8": ("loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
              1956193000, "2339acdf19bfe123f46b971ea35d367a84adb85de43627e1eceafa5a5b2b111e"),
    "dit_ref": ("diffusion_models/minimax_h3_ref2va_int8_convrot.safetensors",
                34038894550, "9eef934046a0671bc8a5daf87100705e1478419c574cfde70c50fbe6885f76a9"),
    "lora_ref4": ("loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors",
                  1956193000, "5b9ab5ade15d0775676d01a907268a69a1468dc6033b3b0d3ded5502f3ebb84c"),
}
# 两套 DiT(结构/config 完全相同,权重不同):t2va/fl2va 用 FL2VA 版 + 8 步 LoRA;ref2va 用 Ref2VA 版 + 4 步 LoRA
# (官方 ComfyUI r2v 模板:用 LoRA 走 4 步,不用走 20 步)。turbo_steps 为官方 set_timesteps 的网格点数(含末尾 0)。
# offload 为分组卸载组文件子目录名(fl2va 沿用已有目录名,免得重建 23G)。
VARIANTS = {
    "fl2va": {"dit": "dit", "lora": "lora8", "component": "transformer", "turbo_steps": 9,
              "offload": {True: "lora8", False: "base"}},
    "ref2va": {"dit": "dit_ref", "lora": "lora_ref4", "component": "transformer_ref", "turbo_steps": 5,
               "offload": {True: "ref2va_lora4", False: "ref2va_base"}},
}


def variant_of(workflow: str) -> str:
    return "ref2va" if workflow == "ref2va" else "fl2va"
BASE_FILES = [          # 官方 diffusers 仓 rev 42ed227e 的权重分片(同仓的小 config/分词器文件不逐个校验)
    ("audio_vae/diffusion_pytorch_model.safetensors", 605429340,
     "52c59e67ba8de5477c81bfbced0327aabf500f1bfdeefd5ee754529241cb26cb"),
    ("vae/diffusion_pytorch_model-00001-of-00003.safetensors", 5061033024,
     "72f4c6be84ac0674f27398cde991dd9d719762f3952c4921aa66b2ce542f6374"),
    ("vae/diffusion_pytorch_model-00002-of-00003.safetensors", 4955986528,
     "2e05e8bc23fa4071043e17fd242be8acd0685e781a43987432b2eae925be4198"),
    ("vae/diffusion_pytorch_model-00003-of-00003.safetensors", 398539336,
     "c05d6ac4b1a33de372799d708531da6320f6a3ce6d1ce6d895e770988e004a39"),
]
BASE_REV = "42ed227ee7df40d41602854ae760620d6eb651fe"
# 官方仓里除权重分片外须在本地的小文件(配置/分词器/处理器/调度器),缺失时按此 rev 从 ModelScope 补
BASE_SMALL = (          # 取自本地已验证可用的官方仓(rev 42ed227e)实际文件,不手列
    "audio_scheduler/scheduler_config.json",
    "audio_vae/config.json",
    "model_index.json",
    "modular_model_index.json",
    "processor/chat_template.json",
    "processor/merges.txt",
    "processor/preprocessor_config.json",
    "processor/tokenizer_config.json",
    "processor/tokenizer.json",
    "processor/video_preprocessor_config.json",
    "processor/vocab.json",
    "scheduler/scheduler_config.json",
    "text_encoder/chat_template.json",
    "text_encoder/config.json",
    "text_encoder/merges.txt",
    "text_encoder/model.safetensors.index.json",
    "text_encoder/preprocessor_config.json",
    "text_encoder/tokenizer_config.json",
    "text_encoder/tokenizer.json",
    "text_encoder/video_preprocessor_config.json",
    "text_encoder/vocab.json",
    "tokenizer/merges.txt",
    "tokenizer/tokenizer_config.json",
    "tokenizer/tokenizer.json",
    "tokenizer/vocab.json",
    "transformer/config.json",
    "transformer/diffusion_pytorch_model.safetensors.index.json",
    "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors.index.json",
)

# 8 步加速 LoRA:官方步数口径 num_inference_steps 含末尾 0 → 9 个网格点 = 8 次前向
TURBO_STEPS = 9
# 第二遍(放大后修整)的起点 σ:落在各变体加速 LoRA 自己的网格点上(LoRA 只蒸馏过这些点)。shift 12 下
# 8 步网格 [1, .988, .973, .952, .923, .878, 0.8, .632, 0] 与 Ref2VA 4 步网格 [1, .973, .923, 0.8, 0] 都含 0.8,
# 即分别跑末尾 2 步 / 1 步(2026-09-30 主路线定稿口径)。
REFINE_SIGMA = 0.8

# 容量模型(实测标定,不留余量——用户定:上限就是容量极限)。双卡序列并行 + 每卡磁盘分组卸载时,单卡显存占用对序列
# 行数线性:PyTorch 峰值 = 2.5G + 0.157G/千行(16.4k / 38.0k / 58.4k / 73.6k 四点吻合到 ±0.05G),rank1 比 rank0 多约 0.8G;
# 驱动实际占用再加约 3.45G(CUDA 上下文 / cuDNN 工作区 / NCCL 缓冲 / 缓存碎片)。以最紧的 rank1 在 58,352 行时驱动专用
# 15.91G 为锚:占用 = ROW_FIXED_G + ROW_G × 行数。超过卡上可用显存,NVIDIA 驱动会静默溢出到系统内存(慢十几倍),
# 所以上限按"开跑时每卡实际可用显存"现算,取最紧的那张卡。
# 注意:当前 Ring 方式每卡都收齐整条 K/V,加卡几乎不降每行显存(单卡 0.17 → 双卡 0.157G/千行)——加卡只提速不扩容;
# 3 卡以上未实测,公式不含卡数项。换模型/注意力后端须重新标定。
ROW_G = 0.157e-3
ROW_FIXED_G = 15.91 - ROW_G * 58_352        # ≈ 6.75G
IDLE_USED_G = 0.139                          # 标定时空闲卡上本就有的占用(WSL 显示等),已含在锚点里
FPS = 24


def root() -> Path:
    return (models_dir() / SUBDIR).resolve()


def comfy_path(key: str) -> Path:
    return root() / "comfy" / COMFY_FILES[key][0]


def base_dir() -> Path:
    return root() / "base"


def offload_dir() -> Path:
    """去噪阶段磁盘分组卸载的组文件缓存(由 DiT + LoRA 派生,约 23G;带清单,权重或版本变了自动重建)。"""
    return root() / "offload_groups"


def align_instruction(anchors: tuple[str, ...], seconds: float) -> str:
    """官方提示词写作指南(base/docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md §2.1)规定的关键帧对齐指令,须为提示词首行。

    首帧(I2VA)/ 首尾帧(FL2VA)/ 尾帧(L2VA)三种句式逐字照抄;时长格式为两位小数。单镜头(Shot 1 / Shot N=1)。
    """
    s = f"{seconds:.2f}"
    if anchors == ("first",):
        return "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced."
    if anchors == ("first", "last"):
        return ("How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the "
                f"0.00-second mark of the target video; Picture 2 (from Shot 1) aligns with the {s}-second mark of the "
                "target video.")
    if anchors == ("last",):
        return ("How the reference pictures align with the target video — <Picture 1> (from [Shot 1]) aligns with the "
                f"{s}-second mark of the target video.")
    raise ValueError(f"未知的关键帧锚点组合 {anchors}")


def ensure_weights(*, need_te: bool = False, need_dit: bool = False, need_lora: bool = False,
                   need_vae: bool = False, variant: str = "fl2va") -> None:
    """按需确认权重齐全:按大小核对(完整 sha256 只在下载时校验,每次载入都算 68G 的哈希不现实);缺失即从 ModelScope 分段下载并校验。
    同目录只有这一个写入口(下载先写 .part,校验通过才改名),不会出现半截文件被当成就绪。"""
    from ...base import fetch_http_segmented

    todo: list[tuple[str, Path, int, str]] = []
    v = VARIANTS[variant]
    for key, need in (("te", need_te), (v["dit"], need_dit), (v["lora"], need_lora)):
        if need:
            rel, size, sha = COMFY_FILES[key]
            todo.append((f"{MS_COMFY}/{rel}", root() / "comfy" / rel, size, sha))
    if need_vae:
        for rel, size, sha in BASE_FILES:
            todo.append((f"{MS_BASE}/{rel}", base_dir() / rel, size, sha))
    for url, dest, size, sha in todo:
        if dest.is_file():
            if dest.stat().st_size != size:
                raise RuntimeError(f"权重文件大小不符(可能被截断或替换):{dest} 实际 {dest.stat().st_size} ≠ {size};"
                                   f"确认后删除该文件,引擎会重新下载并校验")
            continue
        fetch_http_segmented(url, dest, sha, size=size, desc=dest.name)
    missing = [f for f in BASE_SMALL if not (base_dir() / f).is_file()]
    if missing:
        import requests
        for f in missing:
            r = requests.get(f"{MS_BASE}/{f}", timeout=60)
            r.raise_for_status()
            (base_dir() / f).parent.mkdir(parents=True, exist_ok=True)
            (base_dir() / f).write_bytes(r.content)


# 官方工作流(MiniMaxH3Blocks.get_workflow)的扁平子步骤表(键名本身带点号),按我们的阶段切开
STEPS = {
    "t2va": {"pre": (), "enc": ("text_encoder",), "kf": (),
             "prep": ("denoise.no_keyframe_anchors", "denoise.prepare_layout", "denoise.prepare_latents",
                      "denoise.set_timesteps")},
    "fl2va": {"pre": ("before_encode",), "enc": ("text_encoder",), "kf": ("vae_encoder",),
              "prep": ("denoise.prepare_layout", "denoise.prepare_condition_latents", "denoise.prepare_latents",
                       "denoise.prepare_latents_fl2va", "denoise.set_timesteps")},
    "ref2va": {"pre": ("before_encode",), "enc": ("text_encoder",), "kf": ("vae_encoder",),
               "prep": ("denoise.prepare_layout", "denoise.prepare_condition_latents", "denoise.prepare_latents",
                        "denoise.prepare_latents_ref2va", "denoise.set_timesteps")},
}
DENOISE_STEPS = ("denoise.denoise", "denoise.after_denoise")
DECODE_VIDEO, DECODE_AUDIO = ("decode.video",), ("decode.audio",)


def sub_pipeline(workflow: str, names: tuple[str, ...]):
    """从官方工作流里挑出子步骤组成一条子管线(流程逻辑全走官方代码)。组件一律由调用方本地 from_pretrained 后
    update_components——**禁用 load_components**:官方 modular_model_index.json 把来源写死为 HF 仓名,会联网下载。"""
    from diffusers.modular_pipelines import SequentialPipelineBlocks
    from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3Blocks
    from ...base import hf_offline

    wf = MiniMaxH3Blocks().get_workflow(workflow)
    with hf_offline():
        return SequentialPipelineBlocks.from_blocks_dict({n: wf.sub_blocks[n] for n in names}).init_pipeline(
            str(base_dir()))


def state_to(state, device) -> None:
    """PipelineState 里的张量(含元组/列表里的)整体搬到 device。官方流程默认状态已在执行设备上;
    跨阶段传递时一律在 CPU,进入 GPU 阶段前调用。"""
    import torch

    def _to(v):
        if isinstance(v, torch.Tensor):
            return v.to(device)
        if isinstance(v, (list, tuple)):
            return type(v)(_to(x) for x in v)
        return v
    for k, v in list(state.values.items()):
        state.values[k] = _to(v)


def gpu_count() -> int:
    """可见 GPU 数(与 torch 同口径:设了 ``CUDA_VISIBLE_DEVICES`` 就按它数,否则 nvidia-smi;编排进程不碰 CUDA)。"""
    import os
    import subprocess

    v = os.environ.get("CUDA_VISIBLE_DEVICES")
    if v is not None:
        return len([x for x in v.split(",") if x.strip()])
    out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=True).stdout
    return sum(1 for line in out.splitlines() if line.startswith("GPU "))


def dual_gpu() -> bool:
    """本项目定稿布局 = **恰好两张卡**:文本编码器 / 调制表按层切两卡,去噪双卡序列并行 + 每卡磁盘分组卸载,容量按标定预检。
    其余卡数一律走**单卡官方最低显存方式**(用户 10-05 定:单卡是附加能力,能跑就行,不做实机验证;配方照 diffusers
    MiniMax-H3 文档 Memory 节):权重留在主机内存,按需搬上 cuda:0——文本编码器 ``.model`` 逐层流式、DiT 逐块流式
    (``block_level``、每组 1 块)、视频 VAE 逐层不开流式,调制表只给载入的子模块挂逐层卸载;去噪单进程、官方默认注意力;
    不预检容量、修整不切窗,显存不够即显式 OOM。官方提示主机内存需约 75G(int8)。"""
    return gpu_count() == 2


def capacity_rows(cards: tuple[int, ...] = (0, 1)) -> Optional[int]:
    """按每卡当前可用显存现算的去噪序列行数上限(见 ROW_G 注释)。用 nvidia-smi 查,编排进程不碰 CUDA。
    有别的进程占着显卡(如生产任务)时上限随之变小——宁可显式拒绝,也不静默溢出到系统内存。
    非双卡(单卡官方方式)没有标定 → 返回 None:不预检、不切窗。"""
    import subprocess

    if not dual_gpu():
        return None

    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.total,memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    budgets = []
    for line in out.strip().splitlines():
        idx, total, used = (float(x) for x in line.split(","))
        if int(idx) in cards:
            budgets.append(total / 1024 - max(0.0, used / 1024 - IDLE_USED_G))
    if len(budgets) != len(cards):
        raise RuntimeError(f"nvidia-smi 未列出全部去噪卡 {cards}:{out!r}")
    return max(0, int((min(budgets) - ROW_FIXED_G) / ROW_G))


def turbo_sigmas(num_inference_steps: int = TURBO_STEPS):
    """官方 sigma 网格(含末尾 0),与准备步骤 ``set_timesteps(num_inference_steps)`` 完全同一套;
    传各变体的 ``turbo_steps`` 即该变体加速 LoRA 的网格(缺省 = 8 步 LoRA)。"""
    from diffusers import MiniMaxH3Scheduler
    from ...base import hf_offline

    with hf_offline():
        sch = MiniMaxH3Scheduler.from_pretrained(str(base_dir() / "scheduler"))
    sch.set_timesteps(int(num_inference_steps))
    return sch.sigmas.cpu()


def refine_grid(variant: str, start: float = REFINE_SIGMA):
    """修整用的 σ 段:该变体加速 LoRA 官方网格从 ``start`` 起到 0 的末尾一段。``start`` 须是网格点
    (LoRA 只蒸馏过这些点),否则显式报错。"""
    import torch

    grid = turbo_sigmas(VARIANTS[variant]["turbo_steps"])
    hit = torch.nonzero((grid - float(start)).abs() < 1e-4).flatten()
    if not hit.numel():
        raise ValueError(f"修整起点 σ={start} 不在 {variant} 加速 LoRA 的网格上 {[round(float(x), 4) for x in grid]}")
    return grid[int(hit[0]):]


# 潜空间 2× 超分模型(LBH-123-AI/Minimax_h3_latent_Upscaler,3D 卷积 v1,fp16;Apache-2.0)——sha256 取自 HF LFS 记录
UPSCALER_URL = ("https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler/resolve/main/"
                "minimax_h3_latent_upscaler_3d_conv_v1/minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors")
UPSCALER_FILE = ("upscaler/lbh3d/minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors", 690592672,
                 "043e5a48e161610ef6c3ea974645220354d06fa618abca15f76d084812eb55c2")


def ensure_upscaler() -> Path:
    from ...base import fetch_http_segmented

    rel, size, sha = UPSCALER_FILE
    dest = root() / rel
    if dest.is_file():
        if dest.stat().st_size != size:
            raise RuntimeError(f"超分权重大小不符:{dest} 实际 {dest.stat().st_size} ≠ {size};确认后删除,引擎会重新下载并校验")
        return dest
    fetch_http_segmented(UPSCALER_URL, dest, sha, size=size, desc=dest.name)
    return dest


def snap_frames(num_frames: int) -> int:
    """官方口径:帧数向上取整到视频 VAE 能解的 17n+5(准备步骤内部同样取整);提前算出,供对齐指令里的时长使用。"""
    n = max(0, -(-(int(num_frames) - 5) // 17))
    return 17 * n + 5
