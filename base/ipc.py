"""子进程 → 主进程日志中继(单次推理子进程与批量 worker 共用)。须 top-level 才可被 spawn 子进程 import。"""

from __future__ import annotations

import logging
from typing import Any


class _MpQueueLogHandler(logging.Handler):
    """子进程日志 handler:把记录压成 dict 投进 mp 队列,主进程排空后 ``logger.reinject``。
    只转普通记录,跳过 ``console_only``(心跳刷屏行,不该落库/入流)。"""

    def __init__(self, q: Any) -> None:
        super().__init__()
        self._q = q

    def emit(self, record: logging.LogRecord) -> None:
        if getattr(record, "console_only", False):
            return
        try:
            self._q.put({
                "ts": record.created,
                "level": record.levelname,
                "layer": getattr(record, "layer", "") or "",
                "component": getattr(record, "component", "") or "",
                "message": record.getMessage(),
                "phase": getattr(record, "phase", "") or "",
            })
        except Exception:  # noqa: BLE001
            pass
