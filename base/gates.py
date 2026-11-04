"""运行时闸:重推理闸(heavy_inference_scope,只准管线上下文载 GPU 权重)+ 环境取消探针(cancellation_scope)。"""

from __future__ import annotations

import contextlib
import contextvars
import threading
from typing import Callable

# ── 重推理运行时闸(三档约束的第一档:当场拒绝)─────────────────────────────────
# 静态执法由内核检查器承担(`./runtime/atelier-kernel --check`,拦越界 import);本闸拦"运行时真去载权重":
# 重引擎(HEAVY_INFERENCE=True,由引擎类的声明与"import 推理框架"的自动识别对拍,防漏标)
# 只在管线上下文内允许 __enter__。该上下文由引擎自己的执行入口在批量子进程内打开(见 concurrent.py)。
#
# 语义=**进程级**"有管线在执行"(计数,支持嵌套),不是线程级:管线步内部合法地
# 用线程池并行多卡(实录:S07 按 GPU 起 worker 进 IndexTTS,线程局部标记曾误拒
# 池线程、打死合法任务)。代价如实声明:管线执行期间,其他线程若违规调重引擎,
# 运行时闸不拦(静态执法仍拦其代码);无管线在跑时(违规最常见时刻)照拒。
# 逃生门:GCP_ALLOW_HEAVY_OUTSIDE_PIPELINE=1(手工排障/脚本场景,显式开启)。
_HEAVY_GATE_LOCK = threading.Lock()
_heavy_gate_depth = 0


@contextlib.contextmanager
def heavy_inference_scope():
    """管线执行上下文:仅引擎执行入口在管线批次内打开。进程级计数,嵌套安全。"""
    global _heavy_gate_depth
    with _HEAVY_GATE_LOCK:
        _heavy_gate_depth += 1
    try:
        yield
    finally:
        with _HEAVY_GATE_LOCK:
            _heavy_gate_depth -= 1


def _heavy_gate_open() -> bool:
    return _heavy_gate_depth > 0


# 环境取消探针:子进程模式 infer 等结果时轮询它,命中即强杀子进程并抛出调用方指定的异常。
# 存 (check, exc):check 无参返回 bool;exc 是命中时抛的异常类。管线 runner 注册
# (ctx取消, JobCancelled),使基类无需 import scheduler 域即能让取消被 runner 正确归类为 cancelled。
# contextvar:asyncio.to_thread 会把上下文拷进执行线程,故 runner 线程内注册、同线程的 infer 可见。
_CANCEL_CTX: "contextvars.ContextVar" = contextvars.ContextVar("_engine_cancel", default=None)


@contextlib.contextmanager
def cancellation_scope(check: Callable[[], bool], exc: type = RuntimeError):
    """注册环境取消探针(见 _CANCEL_CTX)。``check`` 命中时,子进程模式的 infer 强杀子进程并抛 ``exc``。"""
    token = _CANCEL_CTX.set((check, exc))
    try:
        yield
    finally:
        _CANCEL_CTX.reset(token)


def _current_cancel():
    """返回当前环境 (check, exc);未注册则 (None, None)。"""
    v = _CANCEL_CTX.get()
    return v if v else (None, None)
