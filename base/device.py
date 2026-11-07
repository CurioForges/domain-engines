"""设备:设备类型、nvidia-smi 真实空闲显存、选卡、内存/显存回收。叶子模块,不依赖 base 包内其他模块。"""

from __future__ import annotations

import gc
import os
from enum import Enum
from typing import Optional


class DeviceType(Enum):
    CPU = "cpu"
    CUDA = "cuda"
    METAL = "mps"

    def __str__(self) -> str:
        return self.value


def _visible_physical() -> Optional[list[int]]:
    """CUDA_VISIBLE_DEVICES 的物理卡号列表(子进程按卡钉住时用);未设置返回 None。"""
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not raw:
        return None
    out = [int(part.strip()) for part in raw.split(",") if part.strip().isdigit()]
    return out or None


def _gpu_free_mb() -> Optional[dict[int, int]]:
    """nvidia-smi 查各卡真实空闲显存(MiB):{卡号: 空闲}。查询失败(无驱动/驱动挂/超时)返回 None。
    不经 torch → 不在调用进程里建 CUDA 上下文。卡号按 nvidia-smi 顺序(与 _get_best_device 同一假设)。"""
    try:
        import subprocess
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free",
                            "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=5)
        if r.returncode != 0:
            return None
        out: dict[int, int] = {}
        for line in r.stdout.strip().splitlines():
            idx, mb = (x.strip() for x in line.split(","))
            out[int(idx)] = int(mb)
        return out
    except Exception:  # noqa: BLE001
        return None


def reclaim_memory() -> None:
    """gc + CUDA 缓存 + malloc_trim,统一还给驱动/内核(与原版一致)。"""
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:  # noqa: BLE001
        pass


def best_device(device_id: Optional[int] = None) -> str:
    """设备自选:-1=cpu;指定 id 校验;auto=真实空闲显存最大的卡(nvidia-smi
    优先,torch 回退);无 torch/无卡=cpu。逻辑与原版逐行同构。"""
    try:
        import torch

        if device_id == -1:
            return "cpu"
        if device_id is not None and device_id >= 0:
            if not torch.cuda.is_available():
                raise ValueError(
                    f"GPU requested (device_id={device_id}) but no CUDA device available")
            if device_id >= torch.cuda.device_count():
                raise ValueError(
                    f"Invalid device_id={device_id}. "
                    f"Available GPUs: {torch.cuda.device_count()}")
            return f"cuda:{device_id}"

        if torch.cuda.is_available():
            best, best_mem = 0, 0
            free = _gpu_free_mb()
            visible = _visible_physical()
            if free is not None:
                for i, mb in free.items():
                    if visible is not None and i not in visible:
                        continue
                    if mb > best_mem:
                        best_mem, best = mb, i
                local = visible.index(best) if visible is not None and best in visible else best
                return f"cuda:{local}"
            for i in range(torch.cuda.device_count()):
                mem = torch.cuda.mem_get_info(i)[0]
                if mem > best_mem:
                    best_mem, best = mem, i
            return f"cuda:{best}"
        return "cpu"
    except ImportError:
        return "cpu"
