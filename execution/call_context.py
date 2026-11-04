"""当前引擎调用的统一标识(call_id)。

日志 phase 与实时进度 key 都用它:一次调用 = 一个 id,前端按 id 聚合。
worker 每收到一条请求就设置;map_concurrent 的 spawn 子进程通过环境变量继承。
"""

from __future__ import annotations

import os

_ENV = 'ATELIER_ENGINE_CALL'
_current: str | None = None


def set_current(call_id: str | None) -> None:
    """设置当前调用的 id；``None`` 表示"本条请求自带没有 id"，但**不清除**继承来的环境变量。

    嵌套引擎（编排器 → 子引擎）的执行 worker 是被父调用起来的，它收到的请求没有自己的
    call_id；若在这里 pop 掉环境变量，子引擎的载入/执行日志就会退回随机短 id，
    前端无法把多阶段日志折进同一张调用卡。新起的、没有继承的 worker 本来就没有该变量，
    因此保留即可。
    """
    global _current
    _current = call_id or None
    if _current:
        os.environ[_ENV] = _current


def current() -> str | None:
    """当前调用 id;子进程(未显式设置)从环境变量继承。"""
    return _current or os.environ.get(_ENV) or None
