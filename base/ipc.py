"""子进程 → 主进程的日志中继（单次推理子进程与批量 worker 共用）。

规则：子进程只把**可序列化、字段受限**的记录压成 dict 交出去；主进程收到后再统一走
``kernel_logging.emit`` 做一次规范化，才交给 ``sdk.logger``。这样即使子进程拿到了奇怪的
对象或自定义级别，也不会把非法记录写进内核。
"""

from __future__ import annotations

import logging
from typing import Any, Callable


class _ForwardingHandler(logging.Handler):
    """把记录压成 dict 交给 sink（mp 队列或 IPC send）。"""

    def __init__(self, sink: Callable[[dict], None], *, identity: str = "") -> None:
        super().__init__()
        self._sink = sink
        self._identity = identity

    def emit(self, record: logging.LogRecord) -> None:
        if getattr(record, "console_only", False):
            return
        try:
            from .kernel_logging import collapse_progress, record_to_payload

            payload = collapse_progress(record_to_payload(record, identity=self._identity))
            if payload is None:      # 进度条重绘被节流掉:不进队列,省 IPC
                return
            self._sink(payload)
        except Exception:  # noqa: BLE001 - 日志转发失败不能影响子进程业务
            pass


class _MpQueueLogHandler(_ForwardingHandler):
    """mp 队列版本：子进程写队列，主进程排空后 emit。"""

    def __init__(self, q: Any, *, identity: str = "") -> None:
        super().__init__(q.put, identity=identity)


def install_sink(sink: Callable[[dict], None], *, identity: str = "", level: int = logging.INFO) -> logging.Logger:
    """子进程：接管 root logger，把记录转发给 sink（替代 0.2 的 attach_worker_sink）。"""
    from .kernel_logging import set_local_sink
    set_local_sink(sink)
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
    root.addHandler(_ForwardingHandler(sink, identity=identity))
    if root.level == logging.NOTSET or root.level > level:
        root.setLevel(level)
    return root


def install_queue_logging(q: Any, *, identity: str = "", level: int = logging.INFO) -> logging.Logger:
    """子进程：用 mp 队列作为 sink。"""
    return install_sink(q.put, identity=identity, level=level)


def set_identity(identity: str) -> None:
    """引擎类解析出来后更新日志身份（替代 0.2 的 logger.set_identity）。"""
    for handler in list(logging.getLogger().handlers):
        if isinstance(handler, _ForwardingHandler):
            handler._identity = identity
