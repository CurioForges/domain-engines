"""常驻的服务类引擎 worker（纯 LLM / HTTP 引擎）。

LLMBase / LLMGeneral / Translation / Embedding / Curator / Director / NewsCollect
只调外部服务、不加载本地权重；它们共用**一个**常驻 worker 进程，每次调用仍走
``open → infer/批量 → close`` 的引擎协议，但进程本身复用，不再每次 spawn。

与工具 worker 的区别：这些调用仍在引擎执行槽位内（由 ``execution_slot`` 保证），
因此不会绕过模型推理的串行约束。
"""
from __future__ import annotations

import contextlib
import os
import threading

from .worker_client import WorkerSession

SERVICE_ENGINES = frozenset({
    'LLMBaseEngine', 'LLMGeneralEngine', 'TranslationEngine', 'EmbeddingEngine',
    'CuratorEngine', 'DirectorEngine', 'NewsCollectEngine',
})


class ServiceWorker:
    def __init__(self, profile: str, *, max_rss_mb: float | None = None, log=None):
        self.profile = profile
        self._max_rss_mb = (float(os.environ.get('ATELIER_SERVICE_WORKER_MAX_RSS_MB', '500'))
                            if max_rss_mb is None else float(max_rss_mb))
        self._log = log or (lambda message: None)
        self._worker = None
        self._settings = None
        self._lock = threading.Lock()
        self._closed = False
        self.restarts = 0

    def call(self, runtime_settings, cancelled, on_event, call_id, body):
        """在常驻进程里执行 body(worker)；body 负责 open/infer/close。"""
        with self._lock:
            worker = self._ensure(runtime_settings)
            if self._over_budget(worker):
                self._restart_locked('调用前内存超限')
                worker = self._ensure(runtime_settings)
            worker.call_id = call_id
            worker.on_event = on_event
            worker.cancelled = cancelled
            try:
                result = body(worker)
            except BaseException:
                self._drop()   # 取消/超时/异常后进程状态不可信，下次重建
                raise
            if self._over_budget(worker):
                self._restart_locked('内存超限')
            return result

    def _ensure(self, runtime_settings):
        if self._closed:
            raise RuntimeError('服务 worker 已关闭')
        worker = self._worker
        if (worker is not None and not worker._closed and worker.process is not None
                and worker.process.poll() is None and runtime_settings == self._settings):
            return worker
        self._drop()
        worker = WorkerSession(self.profile, cancelled=lambda: False,
                               runtime_settings=runtime_settings)
        worker.__enter__()
        self._worker = worker
        self._settings = runtime_settings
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

    def _worker_pid(self, worker):
        return getattr(worker, 'worker_pid', None) or getattr(worker.process, 'pid', None)

    def _rss_mb(self, worker) -> float | None:
        pid = self._worker_pid(worker)
        if not pid:
            return None
        try:
            import psutil
            return psutil.Process(pid).memory_info().rss / (1024 * 1024)
        except Exception:  # noqa: BLE001 - 读不到内存就不回收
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
            self._worker = WorkerSession(self.profile, cancelled=lambda: False,
                                         runtime_settings=settings)
            self._worker.__enter__()
            self._settings = settings
            self.restarts += 1
            where = f'{rss:.0f} MB' if rss is not None else 'unknown'
            self._log(f'服务 worker RSS {where} ≥ {self._max_rss_mb:.0f} MB（{reason}），已回收并重启')
        except Exception as error:  # noqa: BLE001 - 留待下次调用重建
            self._log(f'服务 worker 重启失败: {error}')
