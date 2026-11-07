"""常驻 CPU 工具 worker 池。

轻量工具（ffprobe/音频/图片/视频切片等）不再每次调用都 spawn 一个进程：
每次调用独占一个常驻 worker，用完归还池中复用；空闲不足时**按需新建**，
没有并发数量上限（调用方要多少就起多少，首次约 2 秒，之后复用）。

进程死亡、运行时设置变化或调用取消时丢弃该 worker，下次按需重建。
"""
from __future__ import annotations

import contextlib
import threading

from .worker_client import WorkerSession


class ToolWorkerPool:
    def __init__(self, profile: str):
        self.profile = profile
        self._idle: list[tuple[WorkerSession, object]] = []
        self._busy: set[WorkerSession] = set()
        self._settings: dict[WorkerSession, object] = {}
        self._lock = threading.Lock()
        self._closed = False

    def acquire(self, runtime_settings):
        """取一个空闲 worker；没有就新建（不限制并发）。"""
        with self._lock:
            if self._closed:
                raise RuntimeError('工具 worker 池已关闭')
            while self._idle:
                worker, settings = self._idle.pop()
                if (not worker._closed and worker.process is not None
                        and worker.process.poll() is None and settings == runtime_settings):
                    self._busy.add(worker)
                    self._settings[worker] = runtime_settings
                    return worker
                self._close(worker)
        worker = WorkerSession(self.profile, cancelled=lambda: False,
                               runtime_settings=runtime_settings)
        worker.__enter__()
        with self._lock:
            self._busy.add(worker)
            self._settings[worker] = runtime_settings
        return worker

    def release(self, worker: WorkerSession) -> None:
        """归还健康 worker；已死/已关闭的直接清理。"""
        with self._lock:
            settings = self._settings.pop(worker, None)
            self._busy.discard(worker)
            if (not self._closed and not worker._closed and worker.process is not None
                    and worker.process.poll() is None):
                worker.cancelled = lambda: False
                worker.on_event = lambda event: None
                worker.call_id = None
                self._idle.append((worker, settings))
                return
            self._close(worker)

    def discard(self, worker: WorkerSession) -> None:
        """请求失败/取消/超时后丢弃，不回到池中。"""
        with self._lock:
            self._settings.pop(worker, None)
            self._busy.discard(worker)
            self._close(worker)

    def close_all(self) -> None:
        with self._lock:
            self._closed = True
            idle, self._idle = self._idle, []
            busy = list(self._busy)
            self._busy.clear()
            self._settings.clear()
        for worker, _ in idle:
            self._close(worker)
        for worker in busy:
            self._close(worker)

    @staticmethod
    def _close(worker: WorkerSession) -> None:
        with contextlib.suppress(Exception):
            worker.close()
