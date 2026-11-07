"""单次推理子进程模式(重引擎:故障隔离 + 完美回收)。BaseModel 经 mixin 获得这些方法,行为与拆分前一致。"""

from __future__ import annotations

import contextlib
import logging
import os
import threading
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

from .envs import _SPAWN_EXEC_LOCK, _rebind_site_packages, env_paths
from .gates import _current_cancel, heavy_inference_scope
from .ipc import _MpQueueLogHandler, install_queue_logging
from .kernel_logging import emit as emit_log


class _SubprocessInferMixin:
    """BaseModel 的单次推理子进程方法(拆自 base.py,方法体逐字未改)。"""

    # ── 单次推理子进程模式(重引擎:故障隔离 + 完美回收)────────────────────────────
    def _subprocess_enabled(self) -> bool:
        """本引擎单次推理是否走子进程。SUBPROCESS_INFER 未声明(None)则取 HEAVY_INFERENCE。"""
        if self.CPU_ONLY:                   # CPU 轻引擎恒走子进程(内存回收 + 屏蔽 GPU)
            return True
        v = self.SUBPROCESS_INFER
        return self.HEAVY_INFERENCE if v is None else bool(v)

    def _enter_subprocess(self) -> None:
        """spawn 一个常驻子进程:把**未加载的 self**(cloudpickle)送进去在那边载模型,
        之后 infer() 走 RPC。子进程原生崩溃只隔离在子进程,父进程(task-worker)存活。"""
        import multiprocessing as _mp
        import multiprocessing.spawn as _mp_spawn
        import queue as _queue

        import cloudpickle

        mpctx = _mp.get_context("spawn")   # CUDA 必须 spawn
        req_q, res_q, log_q, ready_q = mpctx.Queue(), mpctx.Queue(), mpctx.Queue(), mpctx.Queue()
        # 跨环境:本引擎声明了 ENV 则子进程换解释器 + 换 site-packages(缺一不可,见 env_paths)
        child_py, child_sp = env_paths(self.ENV) if self.ENV else ("", "")

        self._in_worker = True                     # 子进程副本标记为"在 worker 内"→ 那边 __enter__ 进程内直载
        try:
            blob = cloudpickle.dumps(self)         # 此刻 self 无队列/未加载,可 pickle
        except Exception as e:                     # 显式失败(铁律#4):点名不可序列化,别抛裸 PicklingError
            self._in_worker = False
            raise RuntimeError(
                f"{type(self).__name__} 无法送进子进程:实例不可 pickle({e})。重引擎 __init__ "
                "只应存轻量配置,勿在其中建锁/文件句柄/CUDA handle 等不可序列化对象") from e
        self._in_worker = False

        # ⚠ multiprocessing 的 set_executable 是 **spawn 模块的全局状态**(实测:新建 context
        # 也读同一个),不是 per-context。故"设置→起进程→还原"必须在全局锁内做,
        # 否则两个不同 ENV 的引擎并发 spawn 会互相踩到对方的解释器。
        with _SPAWN_EXEC_LOCK:
            prev_exe = _mp_spawn.get_executable()
            if child_py:
                mpctx.set_executable(child_py)
            try:
                proc = mpctx.Process(
                    target=_mp_rpc_worker,
                    args=(blob, req_q, res_q, log_q, ready_q, child_sp, self.CPU_ONLY), daemon=False)
                proc.start()
            finally:
                if child_py:
                    mpctx.set_executable(prev_exe)
        if child_py:
            logger.info("%s: 子进程走专属环境 ENV=%s %s", type(self).__name__, self.ENV, child_py, extra={'layer': "ENGINES", 'component': type(self).__name__})
        self._sp_proc = proc
        self._sp_req_q, self._sp_res_q, self._sp_log_q = req_q, res_q, log_q
        # 单 worker 顺序处理:同实例多线程并发 infer 时,请求→响应须成对不交叉(否则结果错配)。
        # 契约(base doc:无状态则同实例可多线程 infer)靠此锁在子进程模式下续存——并发调用串行化。
        self._sp_lock = threading.Lock()

        # 日志中继线程:排空 log_q → reinject 回主进程(保真 + 落库 + SSE),复用 map_concurrent 的构件
        self._sp_stop_log = threading.Event()

        def _drain() -> None:
            while not self._sp_stop_log.is_set():
                try:
                    rec = log_q.get(timeout=0.2)
                except _queue.Empty:
                    continue
                if rec is None:
                    break
                with contextlib.suppress(Exception):
                    emit_log(getattr(self, 'sdk', None), rec)
            with contextlib.suppress(Exception):
                while True:
                    rec = log_q.get_nowait()
                    if rec is None:
                        break
                    emit_log(self.sdk, rec)

        self._sp_log_thread = threading.Thread(target=_drain, daemon=True)
        self._sp_log_thread.start()

        # 等子进程载模型就绪(或加载即崩)。载 FLUX 可 ~30s,故轮询 liveness 而非死等。
        while True:
            try:
                ok, err = ready_q.get(timeout=0.5)
                break
            except _queue.Empty:
                if not proc.is_alive():
                    rc = proc.exitcode
                    self._sp_teardown()
                    raise RuntimeError(
                        f"{type(self).__name__} 子进程加载即崩 rc={rc}(原生故障已隔离,task-worker 存活)")
        if not ok:
            self._sp_teardown()
            raise RuntimeError(f"{type(self).__name__} 子进程加载失败: {err}")
        self._is_loaded = True

    def _rpc_infer(self, args: tuple, kwargs: dict, quiet: bool, suppress_logs: bool,
                   cancelled: Optional[Callable[[], bool]] = None) -> Any:
        """把一次 infer 的参数送进子进程执行、取回结果(start/finish 日志在子进程内打、经队列中继)。

        锁串行化:单 worker 顺序处理,同实例多线程并发 infer 时请求→响应须成对,否则跨线程结果错配。
        取消:显式 ``cancelled`` 优先,否则用环境探针(cancellation_scope);命中即**强杀子进程**并抛
        环境指定异常(管线里=JobCancelled)——这才让"取消/卡死一个原生调用"真正可中断(进程内做不到)。
        """
        import queue as _queue
        if cancelled is not None:
            check, cexc = cancelled, RuntimeError
        else:
            check, cexc = _current_cancel()
        with self._sp_lock:
            self._sp_req_q.put((args, kwargs, quiet, suppress_logs))
            while True:
                try:
                    ok, payload = self._sp_res_q.get(timeout=0.5)
                    break
                except _queue.Empty:
                    if not self._sp_proc.is_alive():
                        rc = self._sp_proc.exitcode
                        self._sp_teardown()
                        self._is_loaded = False
                        raise RuntimeError(
                            f"{type(self).__name__} 推理子进程意外退出 rc={rc}"
                            "(原生崩溃已隔离,task-worker 存活,任务可重试)")
                    if check is not None and check():        # 任务取消/卡死:强杀子进程,立即脱身
                        self._sp_teardown(force=True)         # 子进程正忙/卡死,直接 terminate 不等优雅退出
                        self._is_loaded = False
                        raise (cexc or RuntimeError)(
                            f"{type(self).__name__} 推理已取消,子进程已强杀")
            if not ok:
                repr_exc, tb = payload
                raise RuntimeError(f"{type(self).__name__} 子进程推理失败: {repr_exc}\n{tb}")
            return payload

    def _sp_teardown(self, force: bool = False) -> None:
        """拆子进程:优雅(哨兵→join)或强杀(force=True,取消/卡死时直接 terminate);
        停日志线程;清队列/句柄(幂等)。"""
        import contextlib as _c
        proc = self._sp_proc
        if proc is None:
            return
        if force:
            with _c.suppress(Exception):
                proc.terminate()                  # 子进程正忙/卡死:不等优雅退出,直接杀
        else:
            with _c.suppress(Exception):
                if proc.is_alive():
                    self._sp_req_q.put(None)      # 请求循环退出哨兵(空闲子进程即刻退出)
            with _c.suppress(Exception):
                proc.join(timeout=10)
        with _c.suppress(Exception):
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5)
        # 停日志中继
        with _c.suppress(Exception):
            self._sp_stop_log.set()
            self._sp_log_q.put(None)
        with _c.suppress(Exception):
            self._sp_log_thread.join(timeout=3)
        # mp.Queue 有后台 feeder 线程:未排空即 join 会挂 → cancel 掉
        for _q in (self._sp_req_q, self._sp_res_q, self._sp_log_q):
            if _q is None:
                continue
            with _c.suppress(Exception):
                _q.cancel_join_thread()
        self._sp_proc = None
        self._sp_req_q = self._sp_res_q = self._sp_log_q = None


def _mp_rpc_worker(self_blob: bytes, req_q: Any, res_q: Any,
                   log_q: Any, ready_q: Any, site_dir: str = "", hide_gpu: bool = False) -> None:
    """单次推理子进程入口:载入送来的(未加载)引擎实例,常驻服务 infer 请求。

    与 _mp_worker(批量)的区别:这里是**一个常驻实例 + RPC 循环**——模型每 context 只载一次、
    多次 infer 复用。实例已在父进程标 _in_worker=True → 这里 __enter__/infer 走进程内路径
    (不再嵌套 spawn)。原生崩溃(SIGABRT)直接带走本子进程,父进程从 res_q 超时+liveness 侦测到、
    抛干净错误,task-worker 存活。
    """
    if hide_gpu:                    # CPU_ONLY:在任何 CUDA 初始化之前屏蔽显卡 → 本进程物理上碰不到 GPU
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if site_dir:                    # 跨环境:必须在 import cloudpickle / 反序列化实例**之前**换路径,
        _rebind_site_packages(site_dir)   # 否则引擎模块的重依赖会从父环境解析(见该函数文档)
    import traceback

    import cloudpickle

    # 日志:摘子进程控制台(父进程 reinject 再进控制台/库/流,别双份),记录走 SDK sink
    with contextlib.suppress(Exception):
        install_queue_logging(log_q)

    engine = None
    try:
        engine = cloudpickle.loads(self_blob)
        from .ipc import set_identity
        set_identity(type(engine).__name__)
        engine._in_worker = True                 # 双保险:进程内路径,不嵌套 spawn
        # 父进程本在管线上下文内(重引擎闸已开)→ 子进程内也开闸放行
        with heavy_inference_scope():
            engine.__enter__()                   # 在本子进程内载模型上 GPU
            ready_q.put((True, None))            # 通知父进程:就绪
            while True:
                req = req_q.get()                # 阻塞等下一次推理请求
                if req is None:                  # 退出哨兵
                    break
                args, kwargs, quiet, suppress_logs = req
                try:
                    out = engine.infer(*args, suppress_logs=suppress_logs, quiet=quiet, **kwargs)
                    res_q.put((True, out))
                except Exception as exc:  # noqa: BLE001
                    res_q.put((False, (repr(exc), traceback.format_exc())))
    except Exception as exc:  # noqa: BLE001 —— 加载/进入失败:经 ready_q 报错
        with contextlib.suppress(Exception):
            ready_q.put((False, f"{exc!r}\n{traceback.format_exc()}"))
    finally:
        if engine is not None:
            with contextlib.suppress(Exception):
                engine.release()
