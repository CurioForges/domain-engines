"""单进程常驻工具 worker。

所有轻量工具（ffprobe / 音频 / 图片 / 视频切片合流 / 来源探测）共用**一个**
常驻 worker 进程：调用方各自异步等待，进程内串行执行，不再按调用 spawn 进程。

回收策略按**进程内存**而非时间：一次调用结束（=没有任务）时若 worker 的
RSS 超过阈值（环境变量 ``ATELIER_TOOL_WORKER_MAX_RSS_MB``，默认 500 MB），
立即关闭旧进程并**重启**一个新进程，避免长期运行后的内存/缓存膨胀。
"""
from __future__ import annotations

import contextlib
import os
import threading

from .worker_client import WorkerSession


class ToolWorker:
    def __init__(self, profile: str, *, max_rss_mb: float | None = None, log=None):
        self.profile = profile
        self._max_rss_mb = (float(os.environ.get('ATELIER_TOOL_WORKER_MAX_RSS_MB', '500'))
                            if max_rss_mb is None else float(max_rss_mb))
        self._log = log or (lambda message: None)
        self._worker = None
        self._settings = None
        self._lock = threading.Lock()
        self._closed = False
        self.restarts = 0

    # -- 生命周期 ---------------------------------------------------------
    def call(self, runtime_settings, cancelled, on_event, call_id,
             module, operation, kwargs, input_root):
        """在常驻进程里执行一次工具调用；并发调用在此串行排队。"""
        with self._lock:
            worker = self._ensure(runtime_settings)
            if self._over_budget(worker):
                self._restart_locked('调用前内存超限')
                worker = self._ensure(runtime_settings)
            worker.call_id = call_id
            worker.on_event = on_event
            worker.cancelled = cancelled
            try:
                result = worker.request('tool', module=module, operation=operation,
                                        kwargs=kwargs, input_root=input_root)
            except BaseException:
                self._drop()   # 取消/超时/异常后进程状态不可信，下次重建
                raise
            # 请求已结束 = 没有任务；超限则立刻换新进程，给下一次调用留出干净环境。
            if self._over_budget(worker):
                self._restart_locked('内存超限')
            return result

    def _ensure(self, runtime_settings):
        if self._closed:
            raise RuntimeError('工具 worker 已关闭')
        worker = self._worker
        if (worker is not None and not worker._closed and worker.process is not None
                and worker.process.poll() is None and runtime_settings == self._settings):
            return worker
        self._drop()
        worker = self._spawn(runtime_settings)
        self._worker = worker
        self._settings = runtime_settings
        return worker

    def _spawn(self, runtime_settings):
        worker = WorkerSession(self.profile, cancelled=lambda: False,
                               runtime_settings=runtime_settings)
        worker.__enter__()
        return worker

    def _drop(self):
        worker, self._worker = self._worker, None
        self._settings = None
        if worker is not None:
            with contextlib.suppress(Exception):
                worker.close()

    def restart(self):
        with self._lock:
            self._restart_locked('手动')

    def close(self):
        self._closed = True
        with self._lock:
            self._drop()

    # -- 内存回收 ---------------------------------------------------------
    def _worker_pid(self, worker):
        return getattr(worker, 'worker_pid', None) or getattr(worker.process, 'pid', None)

    def _rss_mb(self, worker) -> float | None:
        pid = self._worker_pid(worker)
        if not pid:
            return None
        try:
            import psutil
            return psutil.Process(pid).memory_info().rss / (1024 * 1024)
        except Exception:  # noqa: BLE001 - 读不到内存就不做回收
            return None

    def _over_budget(self, worker) -> bool:
        if worker is None or self._max_rss_mb <= 0:
            return False
        rss = self._rss_mb(worker)
        return rss is not None and rss >= self._max_rss_mb

    def _restart_locked(self, reason: str):
        worker = self._worker
        if worker is None:
            return
        settings = self._settings
        rss = self._rss_mb(worker)
        self._drop()
        if self._closed:
            return
        try:
            self._worker = self._spawn(settings)
            self._settings = settings
            self.restarts += 1
            where = f'{rss:.0f} MB' if rss is not None else 'unknown'
            self._log(f'工具 worker RSS {where} ≥ {self._max_rss_mb:.0f} MB（{reason}），已回收并重启')
        except Exception as error:  # noqa: BLE001 - 留待下次调用重建
            self._log(f'工具 worker 重启失败: {error}')
