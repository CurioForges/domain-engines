"""H3 DiT 相关的两个重引擎(h3 专属环境,子进程)+ 去噪 worker 入口。设计文档 §10 为定稿方案。

H3ModulationEngine:只载 time_embedder(fp32)+ 50 个 AdaLN(int8,两卡各半),按时间步整表预算调制量(AdaLN 外置,见 adaln.py)。
H3DenoiseEngine:**双卡序列并行 + 每卡磁盘分组卸载**跑完整去噪。引擎自身子进程不碰显卡,只做
  写阶段文件 → torchrun 拉起两个 worker(本模块 ``__main__``)→ 读回结果。worker 每卡一个进程:
  · 导入 torch 前 ``CUDA_VISIBLE_DEVICES=LOCAL_RANK`` 只露自己那张卡(绕 diffusers 0.40 分组卸载"其余模块"组
    从磁盘加载时 ``device=onload_device.type`` 丢设备编号的 bug);
  · WSL2 必需:``NCCL_CUMEM_ENABLE=0``(否则首次通信 Cuda failure 999)、``NCCL_P2P_DISABLE=1``(两卡无 P2P);
  · mmap 零拷贝建模(AdaLN 查表、int8 线性层、原生顺序 SwiGLU、LoRA 旁路;与"两卡按层切分"老路径逐块逐位相等);
  · diffusers 官方磁盘分组卸载,**record_stream=True 必须开**(不开则下一组预取覆盖在用权重,输出成噪点);
  · diffusers 官方 ContextParallelConfig(Ring + ``_native_cudnn`` 注意力;Ring 需要 LSE,默认 SDPA 不支持)。
  容量上限 = 实测 5.84 万行(768p × 8 秒),超出由编排器在准备阶段显式拒绝。

模块顶层只有类定义与纯函数声明(主环境要能 import 引擎类);重依赖全部在函数内导入。
"""
from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Optional

from ...base import BaseModel

logger = logging.getLogger(__name__)
_KW = {"extra": {"layer": "ENGINES", "component": "H3DiT"}}
# 双卡序列并行(diffusers 官方 ContextParallelConfig):Ring、rotate_method=allgather(§10 定稿实测口径),每卡收齐整条
# K/V 再算;Ring 合并分块结果要 LSE,注意力后端用 _native_cudnn(bf16 下与默认 SDPA 余弦约 0.991,画面无可测差别,见 §11)。
_PARTS = {"qkv": "attn.qkv_proj", "out": "attn.out_proj", "fc1": "mlp.fc1", "fc2": "mlp.fc2"}


# ── 权重读取与建模(只在 h3 环境的子进程里执行) ───────────────────────────────

class _MMapST:
    """safetensors 零拷贝只读映射:张量直接落在页缓存上(mode='c':写时复制,不回写文件),不占进程常驻内存。"""

    _DT = {"I8": "int8", "U8": "uint8", "F32": "float32", "F16": "float16", "BF16": "int16"}

    def __init__(self, path: Path) -> None:
        import struct

        import numpy as np
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.hdr = json.loads(f.read(n))
        self.hdr.pop("__metadata__", None)
        self.base = 8 + n
        self.mm = np.memmap(path, dtype=np.uint8, mode="c")

    def get(self, k: str):
        import torch
        h = self.hdr[k]
        a, b = h["data_offsets"]
        t = torch.from_numpy(self.mm[self.base + a: self.base + b].view(self._DT[h["dtype"]]).reshape(h["shape"]))
        return t.view(torch.bfloat16) if h["dtype"] == "BF16" else t


def _config() -> dict:
    from . import _common as C
    return json.loads((C.base_dir() / "transformer" / "config.json").read_text())


def _linear(f: _MMapST, src: str):
    """src 前缀 → KitchenInt8Linear(有 comfy_quant)或 bf16/fp32 nn.Linear;张量零拷贝。"""
    from torch import nn
    from .kitchen_linear import KitchenInt8Linear, parse_quant
    w = f.get(src + ".weight")
    b = f.get(src + ".bias") if src + ".bias" in f.hdr else None
    if src + ".comfy_quant" in f.hdr:
        return KitchenInt8Linear(w, f.get(src + ".weight_scale"), b, parse_quant(f.get(src + ".comfy_quant")))
    lin = nn.Linear(w.shape[1], w.shape[0], bias=b is not None, device="meta")
    lin.weight = nn.Parameter(w, requires_grad=False)
    if b is not None:
        lin.bias = nn.Parameter(b, requires_grad=False)
    return lin


def _build_core(table: dict, lora: bool, variant: str = "fl2va"):
    """去噪用的 DiT 核心(CPU 上零拷贝,不 dispatch):AdaLN 查表、int8 线性层、原生顺序 SwiGLU、可选加速 LoRA 旁路;
    非 block 键改名用官方 convert_transformer_key(_vendor/convert.py)。``variant`` 选 FL2VA / Ref2VA 权重(结构相同)。"""
    from accelerate import init_empty_weights
    from accelerate.utils import set_module_tensor_to_device
    from diffusers import MiniMaxH3Transformer3DModel
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3RotaryPosEmbed

    from . import _common as C
    from ._vendor.convert import convert_transformer_key
    from .adaln import install
    from .kitchen_linear import LoraBypass, NativeSwiGLU

    cfg = _config()
    with init_empty_weights():
        model = MiniMaxH3Transformer3DModel.from_config(cfg)
    install(model, table)
    v = C.VARIANTS[variant]
    f = _MMapST(C.comfy_path(v["dit"]))
    lo = _MMapST(C.comfy_path(v["lora"])) if lora else None
    done: set[str] = set()
    n_lora = 0
    for kind, blocks, n in (("blocks", model.transformer_blocks, cfg["num_layers"]),
                            ("token_refiner.blocks", model.token_refiner.refiner_blocks, cfg["num_refiner_layers"])):
        for i in range(n):
            blk, p = blocks[i], f"{kind}.{i}."
            mods = {}
            for name, rest in _PARTS.items():
                src = p + rest
                m = _linear(f, src)
                lk = f"diffusion_model.{src}"
                if lo is not None and lk + ".lora_A.weight" in lo.hdr:
                    a, b = lo.get(lk + ".lora_A.weight"), lo.get(lk + ".lora_B.weight")
                    m = LoraBypass(m, a, b, float(lo.get(lk + ".alpha")) / a.shape[0])   # 原生顺序,lora_B 不对调
                    n_lora += 1
                mods[name] = m
                done |= {src + s for s in (".weight", ".weight_scale", ".comfy_quant", ".bias")}
            blk.attn.to_qkv, blk.attn.fused_projections = mods["qkv"], True
            for nm in ("to_q", "to_k", "to_v"):
                if hasattr(blk.attn, nm):
                    delattr(blk.attn, nm)
            blk.attn.to_out[0] = mods["out"]
            blk.ff.net[0] = NativeSwiGLU(mods["fc1"])
            blk.ff.net[2] = mods["fc2"]
            if kind == "blocks":
                done |= {p + "adaln_proj.linear" + s for s in (".weight", ".weight_scale", ".comfy_quant", ".bias")}
    if lo is not None:
        want = sum(1 for k in lo.hdr if k.endswith(".lora_A.weight"))
        if n_lora != want:
            raise RuntimeError(f"LoRA 未全部挂上:挂了 {n_lora} 层,文件里有 {want} 层")
    for k in sorted(set(f.hdr) - done):
        t = f.get(k)
        for tgt, tt in convert_transformer_key(k, t, cfg):
            set_module_tensor_to_device(model, tgt, "cpu", value=tt, dtype=tt.dtype)   # dtype 必须显式给
    meta_bufs = [name for name, buf in model.named_buffers() if buf.is_meta]
    if meta_bufs:
        if meta_bufs != ["rope.inv_freq"]:
            raise RuntimeError(f"未预期的 meta 缓冲 {meta_bufs}")
        v = MiniMaxH3RotaryPosEmbed(cfg["rope_freq_dim"], cfg["rope_theta"]).inv_freq
        set_module_tensor_to_device(model, "rope.inv_freq", "cpu", value=v, dtype=v.dtype)
    left = [n for n, p in model.named_parameters() if p.is_meta] + [n for n, b in model.named_buffers() if b.is_meta]
    if left:
        raise RuntimeError(f"DiT 建模不完整,仍在 meta 上 {len(left)} 个,如 {left[:5]}")
    return model.requires_grad_(False).eval()


def _offload_manifest(lora: bool, variant: str = "fl2va") -> dict:
    import diffusers
    from . import _common as C
    v = C.VARIANTS[variant]
    return {"format": 1, "diffusers": diffusers.__version__, "dit_sha256": C.COMFY_FILES[v["dit"]][2],
            "lora_sha256": C.COMFY_FILES[v["lora"]][2] if lora else None}


def _offload_subdir(lora: bool, variant: str = "fl2va") -> Path:
    from . import _common as C
    return C.offload_dir() / C.VARIANTS[variant]["offload"][lora]


def _prepare_offload_dir(lora: bool, variant: str = "fl2va") -> Path:
    """组文件目录:清单与当前(DiT、LoRA、diffusers 版本)不一致则整目录删掉重建——组文件按张量顺序编号,
    结构或权重一变,复用旧文件会张冠李戴且不报错。只由 rank0 调用。"""
    import shutil
    from . import _common as C
    d = _offload_subdir(lora, variant)
    mf = d / "manifest.json"
    if d.exists() and (not mf.is_file() or json.loads(mf.read_text()) != _offload_manifest(lora, variant)):
        logger.warning("分组卸载组文件与当前权重/版本不符,删除重建:%s", d, **_KW)
        shutil.rmtree(d)
    d.mkdir(parents=True, exist_ok=True)
    return d


def _apply_disk_offload(model, device, d: Path, lora: bool, variant: str = "fl2va") -> None:
    """diffusers 官方磁盘分组卸载:每组 1 块、流式预取、**record_stream=True(必须)**。组文件不存在时首次调用会写出(约 23G)。"""
    import torch
    from diffusers.hooks import apply_group_offloading
    apply_group_offloading(model, onload_device=device, offload_device=torch.device("cpu"), offload_type="block_level",
                           num_blocks_per_group=1, use_stream=True, record_stream=True, offload_to_disk_path=str(d))
    mf = d / "manifest.json"
    if not mf.is_file():
        mf.write_text(json.dumps(_offload_manifest(lora, variant), ensure_ascii=False, indent=1))


# ── 引擎 ─────────────────────────────────────────────────────────────────────

class H3ModulationEngine(BaseModel):
    """AdaLN 调制表:时间步(CPU float32 张量列表)→ {时间步位模式: [每块 (6, 3, hidden) CPU 张量]}。"""

    HEAVY_INFERENCE = True
    ENV = "h3"
    VRAM_GB = 12.3      # 实测两卡 6.1 / 6.1G;超单卡容量 = 模型并行标记
    MODEL_PARALLEL = True   # 双卡时按层切分,不可由批量层按卡复制

    def __init__(self, variant: str = "fl2va") -> None:
        super().__init__()
        self.device = "cuda:0"
        self.variant = variant          # 两套 DiT 的 AdaLN / time_embedder 权重不同,调制表按所用 DiT 算

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        from accelerate import init_empty_weights
        from accelerate.utils import set_module_tensor_to_device
        from diffusers import MiniMaxH3Transformer3DModel

        from . import _common as C

        C.ensure_weights(need_dit=True, variant=self.variant)
        cfg = _config()
        with init_empty_weights():
            model = MiniMaxH3Transformer3DModel.from_config(cfg)
        dit = C.comfy_path(C.VARIANTS[self.variant]["dit"])
        f = _MMapST(dit)
        two = C.dual_gpu()                                     # 非双卡:权重留 CPU,按需逐层上卡(见下)
        for src, tgt in (("time_embedder.proj_in", "time_embedder.linear_1"),
                         ("time_embedder.proj_out", "time_embedder.linear_2")):
            for s in (".weight", ".bias"):
                t = f.get(src + s)
                set_module_tensor_to_device(model, tgt + s, "cuda:0" if two else "cpu", value=t, dtype=t.dtype)
        half = cfg["num_layers"] // 2
        for i in range(cfg["num_layers"]):
            model.transformer_blocks[i].adaln_proj.linear = _linear(f, f"blocks.{i}.adaln_proj.linear").to(
                f"cuda:{0 if i < half else 1}" if two else "cpu")
        if not two:                 # 单卡官方方式:只给载入了的子模块挂逐层卸载(其余参数仍在 meta 上,不参与)
            import torch
            from diffusers.hooks import apply_group_offloading
            for sub in [model.time_embedder] + [b.adaln_proj for b in model.transformer_blocks]:
                apply_group_offloading(sub, onload_device=torch.device("cuda", 0), offload_device=torch.device("cpu"),
                                       offload_type="leaf_level")
        self.model = model
        self._model_source = f"{dit}(time_embedder + adaln_proj)"

    def _infer_impl(self, timesteps: list) -> dict:
        from .adaln import compute_table
        return compute_table(self.model, timesteps)


class H3DenoiseEngine(BaseModel):
    """完整去噪:PipelineState(准备阶段产出,CPU)+ 调度器 + 调制表 → 去噪后的 PipelineState(latents 在 CPU)。
    本引擎子进程只编排两个 worker 进程,自身不碰显卡。``workdir`` 放阶段文件(调用方的任务目录)。"""

    HEAVY_INFERENCE = True
    ENV = "h3"
    VRAM_GB = 32.0      # 占满两卡(实测驱动专用显存 15.1 / 15.9G);超单卡容量 = 模型并行标记
    MODEL_PARALLEL = True   # 自行拉起两卡序列并行 worker,不可由批量层按卡复制

    def __init__(self, turbo: bool = True, variant: str = "fl2va") -> None:
        super().__init__()
        self.turbo = bool(turbo)     # 挂加速 LoRA(官方网格);False = 不挂(自研自适应步长用基础模型)
        self.variant = variant
        self.device = "cpu"          # 引擎自身子进程不上卡:计算全在 torchrun 拉起的两个 worker 里

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        from . import _common as C
        C.ensure_weights(need_dit=True, need_lora=self.turbo, variant=self.variant)
        self.model = True
        self._model_source = f"worker:{C.comfy_path(C.VARIANTS[self.variant]['dit'])}"

    def _infer_impl(self, state: Any, scheduler: Any, audio_scheduler: Any, table: dict, workflow: str,
                    workdir: str, steps: tuple[str, ...] | None = None, adaptive: dict | None = None) -> dict:
        """``steps``:要跑的官方子步骤,缺省 = 去噪循环 + 解包;第二遍修整只跑循环(``("denoise.denoise",)``),
        解包由编排器按窗口自己做。

        ``adaptive``(只配合 ``("denoise.denoise",)``):逐步检测、按指标收敛即停。每步取官方的干净估计
        ``x0 = x_t + σ·v``,算其潜空间细节量(见 ``_latent_detail``);连续 ``patience`` 步的相对增幅都 < ``eps``
        即停,并以当步 x0 作为结果。步数不设上限,最多走到调度网格的终点 σ=0。
        字段:``{"grid": (帧数, 潜高, 潜宽), "eps": 0.005, "patience": 2, "min_steps": 2}``。"""
        import socket
        import subprocess
        import time

        import torch

        from . import _common as C

        work = Path(workdir)
        work.mkdir(parents=True, exist_ok=True)
        stage, out = work / "h3_denoise_in.pt", work / "h3_denoise_out.pt"
        out.unlink(missing_ok=True)
        torch.save({"state": state, "scheduler": scheduler, "audio_scheduler": audio_scheduler, "table": table,
                    "workflow": workflow, "turbo": self.turbo, "steps": tuple(steps) if steps else None,
                    "variant": self.variant, "adaptive": adaptive}, stage)
        t0 = time.monotonic()
        import torch.distributed as dist
        if not dist.is_nccl_available():
            # Windows stock torch has no NCCL and its distributed backends cannot
            # initialise.  Keep both cards useful by splitting the 50 transformer
            # blocks across GPU0/GPU1 in one process (layer, not sequence, parallel).
            if not C.dual_gpu():
                raise RuntimeError("H3 去噪无 NCCL 时需要恰好两张可见 GPU 做按层分片")
            logger.info("H3 去噪:tensor.distributed 无 NCCL，改走两卡按层分片", **_KW)
            res = _layer_split(stage)
            stage.unlink(missing_ok=True)
            res["wall_s"] = round(time.monotonic() - t0, 1)
            return res
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        root = Path(__file__).resolve().parents[4]           # 变体根
        env = dict(os.environ, NCCL_CUMEM_ENABLE="0", NCCL_P2P_DISABLE="1", OMP_NUM_THREADS="4",
                   USE_LIBUV="0",   # PyTorch Windows built without libuv: torchrun TCPStore needs this
                   PYTHONPATH=str(root) + os.pathsep + os.environ.get("PYTHONPATH", ""))
        log = work / "h3_denoise_worker.log"
        with open(log, "w") as lf:
            rc = subprocess.run([sys.executable, "-m", "torch.distributed.run",
                                 f"--nproc_per_node={2 if C.dual_gpu() else 1}",      # 非双卡:单进程
                                 f"--master_port={port}", "-m", "domains.engines.media.minimax_h3.dit", str(stage)],
                                cwd=root, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
        if rc != 0 or not out.is_file():
            tail = log.read_text(errors="replace")[-2000:]
            raise RuntimeError(f"H3 去噪 worker 失败(rc={rc}),日志 {log}:\n{tail}")
        res = torch.load(out, weights_only=False)
        stage.unlink(missing_ok=True)
        out.unlink(missing_ok=True)
        res["wall_s"] = round(time.monotonic() - t0, 1)
        return res


# ── worker(torchrun 每卡一个进程执行本模块) ──────────────────────────────────

def _layer_split(stage: Path) -> dict:
    """Two-GPU layer-parallel H3 denoise without torch.distributed.

    Accelerate's ``send_to_device`` is used as a forward pre-hook: every
    transformer block lives on one card and moves the (small) hidden-state /
    AdaLN / rotary arguments to its own card.  The CPU-built model is moved
    block by block; all other submodules stay on GPU0 and ``norm_out`` pulls the
    last block's output back to GPU0 after the loop.  This is the original
    pre-ContextParallel two-card layout (the fallback when NCCL is unavailable).
    """
    import time

    import torch
    from accelerate.utils import send_to_device

    from . import _common as C

    pack = torch.load(stage, weights_only=False)
    model = _build_core(pack["table"], pack["turbo"], pack.get("variant", "fl2va"))
    torch.cuda.set_device(0)
    for name, child in model.named_children():
        if name != "transformer_blocks":
            child.to("cuda:0")
    split = len(model.transformer_blocks) // 2
    for i, block in enumerate(model.transformer_blocks):
        dev = torch.device("cuda", 0 if i < split else 1)
        block.to(dev)

        def _hook(module, args, dev=dev):
            return send_to_device(args, dev)

        block.register_forward_pre_hook(_hook)
    model.norm_out.register_forward_pre_hook(lambda m, args: send_to_device(args, torch.device("cuda", 0)))
    torch.cuda.synchronize()
    state = pack["state"]
    C.state_to(state, "cuda:0")
    pipe = C.sub_pipeline(pack["workflow"], pack.get("steps") or C.DENOISE_STEPS)
    pipe.update_components(scheduler=pack["scheduler"], audio_scheduler=pack["audio_scheduler"],
                           **{C.VARIANTS[pack.get("variant", "fl2va")]["component"]: model})
    t1 = time.monotonic()
    state = pipe(state=state)
    info = {"rank": 0, "layers": [0, split, len(model.transformer_blocks)], "layer_split": True,
            "seconds": round(time.monotonic() - t1, 1),
            "peak_allocated_G": [round(torch.cuda.max_memory_allocated(i) / 2**30, 2) for i in (0, 1)]}
    logger.info("H3 两卡按层分片去噪完成:%s", info, **_KW)
    C.state_to(state, "cpu")
    return {"state": state, "workers": [info]}


def _worker(stage: Path) -> None:
    import datetime
    import time

    import torch
    import torch.distributed as dist
    from diffusers import ContextParallelConfig

    from . import _common as C

    dist.init_process_group("nccl", timeout=datetime.timedelta(hours=2))
    rank, world = dist.get_rank(), dist.get_world_size()
    dev = torch.device("cuda", 0)                              # 本进程只看得见自己那张卡
    torch.cuda.set_device(dev)
    pack = torch.load(stage, weights_only=False)
    state = pack["state"]
    C.state_to(state, dev)
    variant = pack.get("variant", "fl2va")
    model = _build_core(pack["table"], pack["turbo"], variant)
    if world == 1:              # 单卡官方方式(文档 Memory 节消费级配方):DiT 逐块流式卸载到主机内存、官方默认注意力
        model.enable_group_offload(onload_device=dev, offload_device=torch.device("cpu"), offload_type="block_level",
                                   num_blocks_per_group=1, use_stream=True)
    # 双卡:rank0 先准备组文件目录并完成设置(首次会写出组文件),其余进程等它完成再用同一批文件——避免并发写同名文件
    elif rank == 0:
        d = _prepare_offload_dir(pack["turbo"], variant)
        _apply_disk_offload(model, dev, d, pack["turbo"], variant)
        dist.barrier()
    else:
        dist.barrier()
        _apply_disk_offload(model, dev, _offload_subdir(pack["turbo"], variant), pack["turbo"], variant)
    if world > 1:
        model.set_attention_backend("_native_cudnn")     # Ring 合并分块结果要 LSE,默认 SDPA 不返回
        model.enable_parallelism(config=ContextParallelConfig(ring_degree=world, ring_anything=True))
    pipe = C.sub_pipeline(pack["workflow"], pack.get("steps") or C.DENOISE_STEPS)
    pipe.update_components(scheduler=pack["scheduler"], audio_scheduler=pack["audio_scheduler"],
                           **{C.VARIANTS[variant]["component"]: model})
    steps = len(state.get("row_timestep_plan"))
    torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.monotonic()
    curve = None
    if pack.get("adaptive"):
        state, steps, curve = _adaptive_loop(pipe, state, pack["adaptive"], rank)
        for name in (pack.get("steps") or C.DENOISE_STEPS):       # 循环之后的官方步骤(如解包)照常跑
            if name != "denoise.denoise":
                _, state = pipe.blocks.sub_blocks[name](pipe, state)
    else:
        state = pipe(state=state)
    info = {"rank": rank, "steps": steps, "denoise_s": round(time.monotonic() - t0, 1),
            "vram_peak_G": round(torch.cuda.max_memory_allocated(dev) / 2**30, 2)}
    if curve is not None:
        info["detail_curve"] = curve
    infos = [None] * world
    dist.all_gather_object(infos, info)
    if rank == 0:
        C.state_to(state, "cpu")
        torch.save({"state": state, "workers": infos}, stage.with_name("h3_denoise_out.pt"))
        logger.info("H3 去噪完成 %s", infos, **_KW)
    dist.destroy_process_group()


def _latent_detail(x0_rows, grid) -> float:
    """潜空间细节量:把生成视频行还原成 ``(1, 24, T, h, w)``,取空间拉普拉斯绝对值的均值(各通道、各帧平均)。
    只作同一段视频逐步比较的相对量,不跨内容比较。在 CPU 上算(调用方传 CPU 张量),不占显存。"""
    import torch.nn.functional as F
    from .refine import unpatchify
    t, h, w = grid
    lat = unpatchify(x0_rows.float(), t, h, w, 24, (1, 2, 2))[0].permute(1, 0, 2, 3)      # (T, C, h, w)
    k = x0_rows.new_tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]).float()
    k = k.view(1, 1, 3, 3).repeat(lat.shape[1], 1, 1, 1)
    return float(F.conv2d(lat, k, groups=lat.shape[1]).abs().mean())


def _adaptive_loop(pipe, state, cfg: dict, rank: int):
    """误差控制自适应步长(DPM-Solver-12 / Gotta Go Fast 一类的做法,改写到流匹配):只定终点 σ=0 与容差,步数由误差定。

    求解器就是官方调度器的 Euler(``x' = x + (σ-σ')·v``,即官方 ``r·x + (1-r)·x0``),只由误差决定步长:
    每步在起点与终点各取一次速度 v1 / v2(官方去噪器),局部误差 ``E = (σ-σ')/2·(v2-v1)``(= Euler 与 Heun 之差);
    误差取两层中较大者:① 整体——按逐元素 ``atol + rtol·max(|x|,|x'|)`` 归一化后的均方根;② 细节层——误差与 x
    先做空间高通(逐通道拉普拉斯)再同样归一化(整体 RMS 被大块结构主导,看不见细节误差)。err ≤ 1 即接受,
    否则缩短步长重算。接受时终点速度
    即下一步起点速度(复用),所以正常每步只调一次模型,被拒才多一次。落到 σ=0 的一步同样要取终点速度检查误差
    (调制表须含 t=1.0),只有剩余距离已不足一个格点时才直接落地。
    步长更新:``h ← h·clip(0.9·err^(-1/2), 0.2, 2)``(一阶方法的标准控制律)。
    视频与生成音频(第一遍)一起算误差、各走各自的 σ(音频按官方双调度映射)。两卡以 rank0 的判定为准。

    cfg:``grid``(帧, 潜高, 潜宽,只用于记录细节量)· ``sigmas``(调制表已覆盖的 σ 格点,升序,含 0 与起点)·
    ``audio_sigmas``(有生成音频时,与 ``sigmas`` 逐一对应)· ``rtol`` / ``atol`` · ``first``(首步步长)。"""
    import torch
    import torch.distributed as dist
    from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3SetTimestepsStep

    blk = pipe.blocks.sub_blocks["denoise.denoise"]
    den = blk.sub_blocks["denoiser"]
    bs = blk.get_block_state(state)
    nc = int(bs.num_condition_video_rows or 0)
    na = int(bs.num_condition_audio_rows or 0)
    gen_audio = na < bs.audio_indices.numel()
    if gen_audio and "audio_sigmas" not in cfg:
        raise RuntimeError("有生成音频行时须给 audio_sigmas(视频 σ 格点对应的音频 σ)")
    grid = torch.tensor(cfg["sigmas"], dtype=torch.float32)                 # 升序
    a_of = {float(v): float(a) for v, a in zip(cfg["sigmas"], cfg.get("audio_sigmas") or cfg["sigmas"])}
    aug = float(pipe.keyframe_noise_aug)
    rtol, atol = float(cfg["rtol"]), float(cfg["atol"])
    dev = bs.latents.device
    smallest = float(grid[grid > 0].min())

    def velocity(xv, xa, sg: float):
        """在 (x, σ) 处取一次官方去噪器的速度(视频生成行 + 生成音频行)。"""
        bs.latents[nc:] = xv.to(bs.latents.dtype)
        if gen_audio:
            bs.audio_latents[na:] = xa.to(bs.audio_latents.dtype)
        t = 1.0 - torch.tensor(sg, dtype=torch.float32)                      # 与调制表同口径:float32 里算 1-σ
        ta = 1.0 - torch.tensor(a_of[sg], dtype=torch.float32)
        plan = MiniMaxH3SetTimestepsStep.build_row_timesteps(
            bs.video_indices, bs.audio_indices, nc, na, bs.text_indices.numel(), float(t), float(ta),
            max(float(t), aug), 1.0)
        bs.row_timestep_plan = [tuple(p.to(dev) for p in plan)]
        den(pipe, bs, 0, t.to(dev))
        return (bs.noise_pred[0, nc:].float().clone(),
                bs.audio_noise_pred[0, na:].float().clone() if gen_audio else None)

    def sq_err(e, x, xn):
        return float(((e / (atol + rtol * torch.maximum(x.abs(), xn.abs()))) ** 2).sum()), e.numel()

    t_, h_, w_ = cfg["grid"]
    lap_k = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], device=dev).view(1, 1, 3, 3)

    def hp(rows):
        """生成视频行 → (T, 24, h, w) 的空间高通(逐通道拉普拉斯):只留细节层。"""
        import torch.nn.functional as F
        from .refine import unpatchify
        lat = unpatchify(rows, t_, h_, w_, 24, (1, 2, 2))[0].permute(1, 0, 2, 3)
        return F.conv2d(lat, lap_k.repeat(24, 1, 1, 1), groups=24)

    def hf_err(e, x, xn):
        """细节层误差:误差与 x 都做高通,按"atol + rtol·细节幅度"归一化后取均方根。整体 RMS 被大块结构主导,
        细节(高频、能量小)的误差在里面几乎看不见——曾因此步子过大、细节被抹平(DOVER 清晰度垫底)。"""
        he, hx, hn = hp(e), hp(x), hp(xn)
        return float(((he / (atol + rtol * torch.maximum(hx.abs(), hn.abs()))) ** 2).mean()) ** 0.5

    xv = bs.latents[nc:].float().clone()
    xa = bs.audio_latents[na:].float().clone() if gen_audio else None
    sigma = float(grid[-1])                                                  # 起点
    v1v, v1a = velocity(xv, xa, sigma)
    nfe, h, curve, rejected = 1, float(cfg["first"]), [], None
    while sigma > 0:
        want = sigma - h
        nxt = 0.0 if want < smallest else float(grid[grid <= want + 1e-7].max())      # 越过最小格点即落到 0
        if nxt >= sigma:
            nxt = float(grid[grid < sigma].max())
        if rejected is not None and nxt <= rejected:           # 被拒后量化回同一格点会死循环:改取更靠近 σ 的下一格
            closer = grid[(grid > rejected) & (grid < sigma)]
            nxt = float(closer.min()) if closer.numel() else rejected
        floor = rejected is not None and nxt == rejected         # 已是相邻格点仍被拒:格点精度到头,强制接受
        pick = torch.tensor([nxt], device=dev)
        dist.broadcast(pick, src=0)
        nxt = float(pick.item())
        hv, ha = sigma - nxt, a_of[sigma] - a_of[nxt]
        ev = xv + hv * v1v                                                   # 官方 Euler
        ea = xa + ha * v1a if gen_audio else None
        if nxt == 0.0 and sigma <= smallest + 1e-7:                          # 剩余不足一个格点:直接落地
            err, accept = 0.0, True
        else:
            v2v, v2a = velocity(ev, ea, nxt)
            nfe += 1
            s2, n = sq_err(0.5 * hv * (v2v - v1v), xv, ev)
            if gen_audio:
                s2a, na_ = sq_err(0.5 * ha * (v2a - v1a), xa, ea)
                s2, n = s2 + s2a, n + na_
            e_all = (s2 / n) ** 0.5
            e_hf = hf_err(0.5 * hv * (v2v - v1v), xv, ev)
            e = torch.tensor([max(e_all, e_hf)], device=dev)             # 整体与细节两层取严
            dist.broadcast(e, src=0)
            err = float(e.item())
            accept = err <= 1.0 or floor
        if rank == 0:
            d = _latent_detail((xv + sigma * v1v).to("cpu"), cfg["grid"]) if accept else None
            logger.info("H3 误差控制步 σ %.4f→%.4f(步长 %.4f)误差 %.3f %s 累计调用 %d 次%s", sigma, nxt, hv, err,
                        ("接受(格点下限,强制)" if floor and err > 1.0 else "接受") if accept else "拒绝", nfe,
                        "" if d is None else f" 细节 {d:.4f}", **_KW)
        curve.append({"sigma": round(sigma, 4), "next": round(nxt, 4), "err": round(err, 4), "accept": accept,
                      "nfe": nfe})
        if accept:
            xv, xa, sigma, rejected = ev, ea, nxt, None
            if nxt > 0:
                v1v, v1a = v2v, v2a
        else:
            rejected = nxt
        fac = 2.0 if err == 0 else min(2.0, max(0.2, 0.9 * err ** -0.5))
        h = hv * fac
    bs.latents[nc:] = xv.to(bs.latents.dtype)
    if gen_audio:
        bs.audio_latents[na:] = xa.to(bs.audio_latents.dtype)
    blk.set_block_state(state, bs)
    return state, nfe, curve


if __name__ == "__main__":
    # 必须在任何 CUDA 初始化之前:每个 worker 只露自己那张卡
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("LOCAL_RANK", "0")
    os.environ["HF_HUB_OFFLINE"] = "1"
    _worker(Path(sys.argv[1]))
