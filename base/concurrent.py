"""批量并发(纯进程级:每卡一独立子进程,IPC 全焊进基类,调用方无感)。BaseModel 经 mixin 获得 map_concurrent。"""

from __future__ import annotations

import collections
import contextlib
import logging
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Optional, Self, Sequence

logger = logging.getLogger(__name__)

from .device import _gpu_free_mb
from .envs import _SPAWN_EXEC_LOCK, _rebind_site_packages, env_paths
from .gates import heavy_inference_scope
from .ipc import _MpQueueLogHandler, install_queue_logging
from .kernel_logging import emit as emit_log

if TYPE_CHECKING:
    from .model import BaseModel


class _ConcurrentMixin:
    """BaseModel 的批量并发方法(拆自 base.py,方法体逐字未改)。"""

    @classmethod
    def batch_width(cls, ngpu: int, count: int, cap_gb: Optional[float] = None) -> int:
        """引擎域的自动批量宽度:**每卡至多一个实例**,调用方不参与。

        · CPU_ONLY → 1(按卡复制无意义,内存预算未校验前不并发);
        · MODEL_PARALLEL,或单实例显存需求 > 单卡容量 → 1(由引擎内部接管分片);
        · MULTI_STAGE → 1(多阶段编排:每阶段自己占卡,整体不可复制);
        · 其余 → min(可用卡数, 项数),每张卡一个独立实例。

        规则:显存声明只用于"准入"和"是否需要分片",**不用于在同一张卡上塞多个实例**;
        需要单卡多实例的引擎由它自己在进程内解决。
        """
        if cls.CPU_ONLY or cls.MULTI_STAGE:
            return 1
        width = max(1, ngpu)
        if ngpu and (cls.MODEL_PARALLEL or (cls.VRAM_GB > 0 and cap_gb is not None and cls.VRAM_GB > cap_gb)):
            width = 1
        return max(1, min(width, count))

    # ── 批量并发(纯进程级:每卡一独立子进程,IPC 全焊进基类,调用方无感)────────────────
    @classmethod
    def map_concurrent(
        cls,
        items: Sequence[Any],
        work: Optional[Callable[[Self, Any], Any]] = None,
        *,
        max_cards: Optional[int] = None,
        auto_width: bool = False,
        cancelled: Callable[[], bool] = lambda: False,
        on_progress: Optional[Callable[[int, int], None]] = None,
        **init_kwargs: Any,
    ) -> list:
        """批量并发:每卡一**独立子进程**(spawn),父进程逐项派活、跑 ``work(engine, item)``,
        按 ``items`` 原序返回 ``[work 返回值]``。单次推理仍走 ``with cls() as e: e.infer(...)``。

        **调用方式(重要):直接 ``cls.map_concurrent(...)`` 类方法调用,切勿套在 ``with cls()`` 里。**
        本方法**自己在每卡子进程内载模型**;若外面再包 ``with cls() as e:``(``__enter__`` 会在
        主进程/RPC 子进程另载一份),不是省一次载入,而是**白多载一次**。需要跑两批(如 S05 合成 +
        语速修正)就**连调两次** ``cls.map_concurrent(...)``,各自起子进程、各自载,主进程零常驻模型。

        **纯进程级**:各卡进程有独立 CUDA 上下文 + Triton/Python 全局态 → 从根上免疫
        "跨线程 current-device / Triton 并发编译 / forward-hook 串台"这类线程竞态,任何引擎
        都能真多卡并行(不再有 ``_CONCURRENT_SAFE`` 之说)。``work=None`` 走默认(见 _mp_default_work)。

        **IPC 全部由基类承担、调用方无感**:
        · ``work`` 用 **cloudpickle** 序列化 → 调用方照常写捕获上下文的闭包(``lambda engine,
          item: ...``),无需改顶层函数;
        · item / 返回值经队列自动跨进程传递(须可 pickle——普通 dict/list/str/数组均可);
        · 子进程生命周期日志经队列中继回主进程 ``logger.reinject``(保真 layer/component/phase + 落库 + SSE);
        · 加载**跨进程串行化**(mp 锁),避免各进程同时解包权重撑爆 tmpfs、或同时抢显存(载完即放锁、推理并行);
        · **内置聚合 live 进度**:每收一项发一条 ``logger.progress``(SSE 实时"批量并发 X/N",key 按
          类名稳定、收口清行;不落 hub_logs)——所有批量调用自动带进度条,无需各接。``on_progress``
          回调另留给需驱动**任务级**进度的调用方(如 S05→ctx.update);二者都在主进程,不跨进程;
        · 重引擎闸在子进程内开 ``heavy_inference_scope``;异常经队列回传、在主进程抛出。

        **唯一约束**(进程内存隔离的硬事实,非本类可绕):``work`` 要把每项结果 **return** 出来
        (基类原序交回),别指望"在 worker 里原地改共享对象"——那改的是子进程副本、传不回来。
        ``cls.__init__`` 须接受 ``device_id``;``item``/返回值须可 pickle。

        **显存闸**:子类声明 ``VRAM_GB``(单实例峰值)后,若 > 单卡容量即模型并行的单实例引擎
        (自管多卡),无法 per-card 复制 → 本方法**抛 RuntimeError 拒绝并发**,须改用单次 ``infer()``。
        """
        import os
        if cls.ENV and os.environ.get('ATELIER_ENGINE_PROFILE') != cls.ENV:
            if work is not None:
                raise ValueError('跨环境批次须传纯参数，不传 Python work 闭包')
            from domains.engines.execution.worker_client import WorkerSession
            from domains.engines.execution.message_data import EngineData
            from domains.engines.environments.profiles import PROJECT_ROOT
            from domains.engines.execution.worker_context import SETTINGS, relay_event
            codec = EngineData(PROJECT_ROOT / 'engine-artifacts', PROJECT_ROOT / 'pipelines-artifacts')
            def event(message):
                if message['event'] in ('log', 'stage'):
                    relay_event(message)
                elif message['event'] == 'progress' and on_progress is not None:
                    on_progress(message['done'], message['total'])
            with WorkerSession(cls.ENV, cpu_only=cls.CPU_ONLY, cancelled=cancelled, on_event=event) as session:
                output = session.request('map_concurrent', engine=cls.__name__, items=codec.encode(items),
                    init=codec.encode(init_kwargs), max_cards=max_cards, settings=SETTINGS)
                session.finish()
                return codec.decode(output)
        import multiprocessing as _mp
        import multiprocessing.spawn as _mp_spawn
        import queue as _queue
        from multiprocessing.connection import wait as _mp_wait

        import cloudpickle

        n = len(items)
        if n == 0:
            return []

        try:
            import torch
            ngpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
        except Exception:  # noqa: BLE001
            ngpu = 0
        k = ngpu if max_cards is None else min(max_cards, ngpu)
        k = max(1, k)

        # auto_width:由引擎自己按声明的显存需求与硬件决定并发宽度(引擎域统一批量入口使用)。
        # 单实例显存 > 单卡容量,或声明了跨卡模型并行 → 宽度回落到 1,由引擎内部接管分片;
        # 否则按可用卡数铺满(不超过项数)。与显式调用时的失败语义互不影响。
        if auto_width:
            k = cls.batch_width(ngpu, len(items), _card_capacity_gb(ngpu))
        device_ids: list[Optional[int]] = list(range(k)) if ngpu else [None]

        if not auto_width and cls.MULTI_STAGE and len(device_ids) > 1:
            raise RuntimeError(f'{cls.__name__} 是多阶段编排引擎，阶段自己占卡，不能按卡复制多个实例；'
                               '请单次调用或由管线串行多次调用')
        if not auto_width and cls.MODEL_PARALLEL and len(device_ids) > 1:
            raise RuntimeError(f'{cls.__name__} 需要跨卡模型并行，不能按卡复制多个实例；请用顺序 batch')

        # 显存闸:单实例峰值显存 > 单卡容量 = 模型并行的单实例引擎(自管多卡,如 TextErase/
        # FireRedEdit)——各实例已吃掉多张卡,无法在同一批卡上 per-card 复制多实例。显式拒绝
        # 并发(铁律#4:前置条件缺失就抛清晰错,不静默兜底),令调用方走单次 infer()。
        # auto_width 路径已在上面把宽度压到 1,这里是单实例,由引擎自己接管分片。
        if not auto_width and ngpu and cls.VRAM_GB > 0:
            import torch   # ngpu>0 已保证可导入;显式再导让静态检查确定其绑定
            cap_gb = min(
                torch.cuda.get_device_properties(d).total_memory for d in device_ids
            ) / (1024 ** 3)
            if cls.VRAM_GB > cap_gb:
                raise RuntimeError(
                    f"{cls.__name__} 单实例显存需求 {cls.VRAM_GB:.0f}G > 单卡容量 {cap_gb:.0f}G"
                    f"(模型并行·自管多卡),不支持并发复制;"
                    f"请用 `with {cls.__name__}() as e: e.infer(...)` 单实例调用")

        try:
            from domains.engines.config.llm_config import _ENGINE_CFG as _ENGINE_SETTINGS
            engine_cfg = dict(_ENGINE_SETTINGS)
        except Exception:  # noqa: BLE001
            engine_cfg = {}
        work_blob = cloudpickle.dumps(work)   # 闭包也能送进子进程(标准 pickle 送不了 lambda)
        mpctx = _mp.get_context("spawn")       # CUDA 必须 spawn(fork 带不动 CUDA 上下文)
        # 跨环境:声明了 ENV 则各 worker 换解释器 + 换 site-packages(与单次推理路径同一机制)
        child_py, child_sp = ("", "")  # Pool inherits this already-selected execution environment.
        load_lock = mpctx.Lock()   # 跨进程加载串行:防各进程同时解包权重撑爆 tmpfs + 同时抢显存

        # **父进程逐项派活**(每 worker 一条独立 Pipe;worker 做完**同步**回传结果再收下一项)。
        # 不用所有 worker 共享的 mp.Queue 抢活,实录/实测三处缺陷:①非阻塞 get 在另一进程持读锁时
        # 立即抛 Empty → worker 误判收工正常退出、另一卡独跑到底(生产 IndexTTS ~5% 批次);②共享队列
        # 的读/写锁是跨进程信号量,进程持锁时被杀(OOM SIGKILL / 原生崩溃撞上 feeder 线程写)即永不释放,
        # 其余 worker 取不到活或退出挂死;③结果经 feeder 线程异步写出,worker 做完一项紧接着下一项崩溃
        # → 上一项结果随之丢失、被连坐重排。派活模型下:无共享锁、结果落管道才领下一项、父进程确知每个
        # worker 手上是哪一项;并用 connection.wait 同时监听结果与进程退出句柄,worker 一死即刻侦知。
        slots: list[Optional[dict]] = [None] * len(device_ids)
        log_qs: list[Any] = []                  # 每 worker 一条日志队列(死进程攥不住别人的锁)
        retired_qs: list[Any] = []              # 已死 worker 的日志队列:中继线程排空后关闭回收
        log_lock = threading.Lock()

        def _spawn(wid: int) -> dict:                   # 起(或重启)第 wid 张卡的 worker
            dev = device_ids[wid]
            free_before = (_gpu_free_mb() or {}).get(dev) if dev is not None else None
            parent_conn, child_conn = mpctx.Pipe()
            log_q = mpctx.Queue()
            with log_lock:
                log_qs.append(log_q)
            # set_executable 是 spawn 模块全局状态(非 per-context)→ 设置+还原必须在锁内,
            # 否则并发起不同 ENV 的引擎会互相踩(与 _enter_subprocess 同一处理)。
            with _SPAWN_EXEC_LOCK:
                prev_exe = _mp_spawn.get_executable()
                if child_py:
                    mpctx.set_executable(child_py)
                try:
                    # 单卡单实例:多 worker 时把各自进程钉在唯一一张卡上(本地设备号=0);
                    # 单 worker 不钉卡,允许引擎自己跨卡分片。
                    pin = dev if len(device_ids) > 1 else None
                    # device_id 只给"按卡复制"的 worker；单 worker 传 None，让引擎自己决定设备
                    # （跨卡分片的引擎在 MODEL_PARALLEL 下自己接管，构造参数也不必存在）。
                    p = mpctx.Process(
                        target=_mp_worker,
                        args=(cls, pin, init_kwargs, work_blob,
                              child_conn, log_q, load_lock, child_sp, pin, engine_cfg),
                        daemon=False)
                    p.start()
                    logger.info('批量子进程已启动 worker#%d → cuda:%s%s', wid, dev, '（单卡单实例:进程内只可见该卡）' if pin is not None else '', extra={'layer': 'ENGINES', 'component': cls.__name__})
                finally:
                    if child_py:
                        mpctx.set_executable(prev_exe)
            child_conn.close()                          # 父端不持子端:子进程死 → 父端 recv 得 EOF
            return {"p": p, "conn": parent_conn, "log_q": log_q, "ready": False, "busy": None,
                    "free_before": free_before}

        for w in range(len(device_ids)):
            slots[w] = _spawn(w)

        # 日志中继线程:排空各 worker 日志队列 → reinject 回主进程(保真 layer/component/phase + 落库 + SSE)
        stop_log = threading.Event()

        def _drain_q(q: Any) -> bool:
            got_any = False
            while True:
                try:
                    rec = q.get_nowait()
                except (_queue.Empty, OSError, ValueError):
                    return got_any
                got_any = True
                if rec is not None:
                    with contextlib.suppress(Exception):
                        emit_log(getattr(cls, 'sdk', None), rec)

        def _drain_once() -> bool:
            with log_lock:
                qs, dead_qs = list(log_qs), list(retired_qs)
            got_any = any([_drain_q(q) for q in qs])
            for q in dead_qs:                   # 死 worker 的队列:排空残留后关闭,防长批反复重启泄漏 fd/信号量
                _drain_q(q)
                with contextlib.suppress(Exception):
                    q.close()
                with log_lock:
                    retired_qs.remove(q)
                    log_qs.remove(q)
            return got_any

        def _drain_logs() -> None:
            while not stop_log.is_set():
                if not _drain_once():
                    time.sleep(0.1)
            _drain_once()                     # 收尾再排空一次,别落下已入队的行

        log_thread = threading.Thread(target=_drain_logs, daemon=True)
        log_thread.start()

        results: list[Any] = [None] * n
        got = [False] * n                       # idx 已收口(有结果/放弃)
        pending = collections.deque(range(n))   # 待派发(重排项插队首,先补丢失的)
        first_error: Optional[tuple] = None
        stopping = False                        # 取消/出错:不再派新活,等在途项收尾
        collected = 0
        # **故障恢复策略**:worker 一死,只查两项——该卡硬件还在(nvidia-smi 能查到)、剩余显存够再载一份
        # (需求 = 该卡首次载入实测占用 与 声明 VRAM_GB 取大)。
        # · 两项达标 → 在途项推回队首 + 重启该卡;
        # · 硬件查不到 → 该卡下线,在途项推回给余卡;全部卡下线 → 显式失败;
        # · 硬件在但显存不够(多为别的任务临时占着)→ 该卡进"等显存":只要队列里还有待派项就每
        #   _VRAM_POLL_S 秒轮询一次,够了立即重启接活;不下线、不失败,队列空了自然停止轮询。
        # CPU worker(device=None)不查,直接重启。
        footprint_mb: dict[int, int] = {}       # 卡 → 首次载入实测占用(载前空闲 − 就绪后空闲)
        waiting: dict[int, float] = {}          # 等显存的卡 → 上次打"仍在等"日志的时刻
        _VRAM_POLL_S = 5.0
        _WAIT_LOG_S = 60.0

        def _card_state(w: int) -> tuple[str, str]:
            """→ ("ok"|"gone"|"low", 说明)。"""
            dev = device_ids[w]
            if dev is None:
                return "ok", "cpu"
            free = _gpu_free_mb()
            if free is None or dev not in free:
                return "gone", "nvidia-smi 查不到该卡(硬件/驱动异常)"
            need = max(int(cls.VRAM_GB * 1024), footprint_mb.get(w, 0))
            if free[dev] < need:
                return "low", f"剩余显存 {free[dev]}MiB < 需求 {need}MiB"
            return "ok", f"剩余显存 {free[dev]}MiB ≥ 需求 {need}MiB"

        def _dispatch(st: dict) -> None:        # 给已就绪且空闲的 worker 派下一项
            if stopping or not st["ready"] or st["busy"] is not None or not pending:
                return
            idx = pending.popleft()
            try:
                st["conn"].send((idx, items[idx]))
                st["busy"] = idx
            except (OSError, EOFError, BrokenPipeError):
                pending.appendleft(idx)         # 该 worker 已死:退回待派,死亡由退出句柄处理

        def _on_msg(w: int, st: dict, msg: tuple) -> None:
            nonlocal first_error, stopping, collected
            idx, ok, payload = msg
            if idx == "ready":
                st["ready"] = True
                dev = device_ids[w]
                if dev is not None and w not in footprint_mb and st["free_before"] is not None:
                    after = (_gpu_free_mb() or {}).get(dev)
                    if after is not None:
                        footprint_mb[w] = max(0, st["free_before"] - after)
                return
            if idx == "load_error":             # worker 加载/进入失败(Python 层异常,非崩溃)
                first_error = first_error or payload
                stopping = True
                return
            st["busy"] = None
            if got[idx]:
                return
            got[idx] = True
            collected += 1
            if ok:
                results[idx] = payload
            else:
                first_error = first_error or payload
                stopping = True
            # 内置聚合 live 进度(SSE 实时,不落 hub_logs):**仅在调用方没有接 on_progress 时兜底**,
            # 否则同一批会被报两遍(域层的 batch:<call_id> 才是权威计数)。
            # key 按类名稳定 → 前端原地更新同一行。
            if on_progress is None:
                from ..execution.call_context import current as _current_call
                _key = f"call:{_current_call()}" if _current_call() else f"mapconc:{cls.__name__}"
                logger.info(f"批量并发 {collected}/{n}",
                            extra={'ephemeral': True, 'layer': 'ENGINES',
                                   'component': cls.__name__, 'key': _key,
                                   'frac': collected / n})
            else:
                with contextlib.suppress(Exception):
                    on_progress(collected, n)

        def _on_death(w: int, st: dict) -> None:
            ec = st["p"].exitcode
            lost = st["busy"]
            with contextlib.suppress(Exception):
                st["conn"].close()
            with log_lock:
                retired_qs.append(st["log_q"])  # 交中继线程排空残留日志后关闭
            slots[w] = None
            where = f"worker#{w}(cuda:{device_ids[w]})"
            if lost is not None and not got[lost] and not stopping:
                pending.appendleft(lost)           # 在途项推回队首(无论本卡是否重启,余卡也能接)
                what = f"在途 item#{lost} 已推回队列"
            else:
                what = "无在途项(空闲/载入中)"
            if stopping or collected >= n:
                return                             # 取消/出错/收齐 → 不再重启
            state, why = _card_state(w)
            if state == "ok":
                slots[w] = _spawn(w)               # 硬件在 + 显存够 → 重启该卡
                logger.warning("map_concurrent(%s): %s猝死 exitcode=%s,%s;%s → 重启该卡", cls.__name__, where, ec, what, why, extra={'layer': "ENGINES", 'component': cls.__name__})
            elif state == "low":
                waiting[w] = time.monotonic()      # 显存暂不够 → 等显存,主循环轮询
                logger.warning("map_concurrent(%s): %s猝死 exitcode=%s,%s;%s → 等显存(每%.0fs轮询)", cls.__name__, where, ec, what, why, _VRAM_POLL_S, extra={'layer': "ENGINES", 'component': cls.__name__})
            else:
                logger.error("map_concurrent(%s): %s猝死 exitcode=%s,%s;%s → 该卡下线", cls.__name__, where, ec, what, why, extra={'layer': "ENGINES", 'component': cls.__name__})

        def _poll_waiting() -> None:
            """等显存的卡:队列有待派项才查;够了重启,卡没了下线,仍不够则每 _WAIT_LOG_S 打一行。"""
            if not pending or stopping:
                return
            for w in list(waiting):
                state, why = _card_state(w)
                where = f"worker#{w}(cuda:{device_ids[w]})"
                if state == "ok":
                    del waiting[w]
                    slots[w] = _spawn(w)
                    logger.warning("map_concurrent(%s): %s 显存已够(%s)→ 重启该卡接活", cls.__name__, where, why, extra={'layer': "ENGINES", 'component': cls.__name__})
                elif state == "gone":
                    del waiting[w]
                    logger.error("map_concurrent(%s): %s 等显存期间%s → 该卡下线", cls.__name__, where, why, extra={'layer': "ENGINES", 'component': cls.__name__})
                elif time.monotonic() - waiting[w] >= _WAIT_LOG_S:
                    waiting[w] = time.monotonic()
                    logger.warning("map_concurrent(%s): %s 仍在等显存:%s,待派 %d 项", cls.__name__, where, why, len(pending), extra={'layer': "ENGINES", 'component': cls.__name__})

        last_poll = 0.0
        try:
            while collected < n:
                if cancelled() and not stopping:
                    stopping = True
                live = [(w, st) for w, st in enumerate(slots) if st is not None]
                if stopping and all(st["busy"] is None for _, st in live):
                    break                              # 取消/出错且无在途 → 收工
                if waiting and time.monotonic() - last_poll >= _VRAM_POLL_S:
                    last_poll = time.monotonic()
                    _poll_waiting()
                    live = [(w, st) for w, st in enumerate(slots) if st is not None]
                if not live:
                    if not waiting:                    # 未收齐、无活卡、也无卡在等显存 → 显式失败
                        first_error = first_error or (
                            f"全部卡已下线(硬件/驱动查不到),剩 {n - collected}/{n} 项未完成", "")
                        break
                    time.sleep(0.5)                    # 全部卡都在等显存:不失败,继续轮询
                    continue
                ready = set(_mp_wait([st["conn"] for _, st in live]
                                     + [st["p"].sentinel for _, st in live], timeout=0.5))
                for w, st in live:
                    dead = st["p"].sentinel in ready
                    if st["conn"] in ready or dead:
                        # 先收完管道里已到的消息(进程死前可能已回传结果),再判死亡
                        try:
                            while st["conn"].poll():
                                _on_msg(w, st, st["conn"].recv())
                        except (EOFError, OSError):
                            dead = True
                    if dead or not st["p"].is_alive():
                        st["p"].join(timeout=5)
                        _on_death(w, st)
                    else:
                        _dispatch(st)
                for st in slots:                       # 新重启的 worker 就绪前 _dispatch 自然跳过
                    if st is not None:
                        _dispatch(st)
        finally:
            if on_progress is None:   # 只清自己开过的那行(调用级进度由域收口)
                from ..execution.call_context import current as _current_call
                _key = f"call:{_current_call()}" if _current_call() else f"mapconc:{cls.__name__}"
                logger.info("", extra={'ephemeral': True, 'layer': 'ENGINES',
                            'component': cls.__name__, 'key': _key, 'done': True})
            live_st = [st for st in slots if st is not None]
            for st in live_st:                         # 收工哨兵
                with contextlib.suppress(Exception):
                    st["conn"].send(None)
            for st in live_st:
                st["p"].join(timeout=30)
            for st in live_st:
                if st["p"].is_alive():
                    st["p"].terminate()
                with contextlib.suppress(Exception):
                    st["conn"].close()
            stop_log.set()
            log_thread.join(timeout=5)
            # mp.Queue 有后台 feeder 线程:残留缓冲会让本进程退出时卡在 feeder join 上。
            # cancel_join_thread 令 feeder 不阻塞退出;成功路径队列已排空,此调用无害。
            for _q in log_qs:
                with contextlib.suppress(Exception):
                    _q.cancel_join_thread()
                with contextlib.suppress(Exception):
                    _q.close()

        if first_error is not None:
            msg, tb = first_error if isinstance(first_error, tuple) else (str(first_error), "")
            raise RuntimeError(f"map_concurrent 子进程失败: {msg}\n{tb}")
        return results


# ── 进程级并发的模块级构件(须 top-level 才可被 spawn 子进程 import/pickle)──────────

def _mp_default_work(engine: "BaseModel", item: Any) -> Any:
    """默认 work:直接调 engine.infer。item 为 dict→关键字、tuple/list→位置、否则单参。"""
    if isinstance(item, dict):
        return engine.infer(**item)
    if isinstance(item, (tuple, list)):
        return engine.infer(*item)
    return engine.infer(item)


def _card_capacity_gb(ngpu: int) -> Optional[float]:
    """最小一张卡的总显存(GB);无 GPU 返回 None。"""
    if not ngpu:
        return None
    import torch
    return min(torch.cuda.get_device_properties(d).total_memory for d in range(ngpu)) / (1024 ** 3)


def _mp_worker(cls: type, device_id: Optional[int], init_kwargs: dict,
               work_blob: bytes, conn: Any, log_q: Any, load_lock: Any,
               site_dir: str = "", pin_device: Optional[int] = None,
               engine_cfg: Optional[dict] = None) -> None:
    """spawn 子进程入口:独占一张卡,**逐项收父进程派的活**、跑 ``work(engine, item)``,同步回传。

    协议(独立 Pipe,无跨 worker 共享锁):载完发 ``("ready",…)``;收 ``(idx, item)`` → 回
    ``(idx, ok, payload)``;收 ``None`` = 收工。``Connection.send`` 同步写入管道,**结果落管道后
    才收下一项** → 下一项崩溃不会连带丢上一项结果。加载失败回 ``("load_error", False, (repr, tb))``。
    进程隔离 = 各有自己的 CUDA 上下文 + Triton/Python 全局态,免疫线程级竞态。
    ``work`` 经 cloudpickle 传入(支持闭包);加载在 ``load_lock`` 下跨进程串行(载完即放锁,
    推理并行);日志摘掉本进程控制台、改经 mp 队列中继回主进程(避免双份 + 保真落库/SSE)。

    ``site_dir`` 非空 = 该引擎声明了专属依赖环境,须在反序列化前换 site-packages
    (与 _mp_rpc_worker 同理,见 _rebind_site_packages)。

    ``pin_device`` 非空 = 多卡并发时把本进程**只可见**一张卡(单卡单实例的硬隔离):
    引擎即使忽略 ``device_id`` 也落不回别的卡;此时传入的 ``device_id`` 已是本进程的本地
    下标 0。单实例(k=1)不钉卡,允许引擎自己跨卡分片。
    """
    if pin_device is not None:
        import os
        os.environ["CUDA_VISIBLE_DEVICES"] = str(pin_device)
    if site_dir:                    # 跨环境:必须在 import cloudpickle / 反序列化实例**之前**换路径,
        _rebind_site_packages(site_dir)   # 否则引擎模块的重依赖会从父环境解析(见该函数文档)

    if engine_cfg:
        # spawn 是全新解释器：模块级 _ENGINE_CFG 不会随 fork 继承，
        # 不 prime 会让 LLM 引擎回落到 OLLAMA_HOST（通常是服务端监听地址 0.0.0.0）。
        try:
            from domains.engines.config.llm_config import prime_engine_config
            prime_engine_config(engine_cfg)
        except Exception:  # noqa: BLE001 - 非 LLM 引擎不依赖这份配置
            pass
    import traceback

    import cloudpickle

    # 日志:摘子进程控制台(父进程 reinject 会再进控制台/库/流,别双份),记录走 SDK sink
    with contextlib.suppress(Exception):
        install_queue_logging(log_q, identity=cls.__name__)

    work = cloudpickle.loads(work_blob)
    wf = work if work is not None else _mp_default_work
    engine = None
    try:
        # pinned child sees exactly one GPU: always use the local ordinal 0.
        local_device = 0 if pin_device is not None else device_id
        if local_device is not None and local_device >= 0:
            with contextlib.suppress(Exception):
                import torch
                torch.cuda.set_device(local_device)
        # 子进程专为本批推理而生,父进程本在管线上下文内 → 开重引擎闸放行
        with heavy_inference_scope():
            # 加载跨进程串行(防同时解包权重撑爆 tmpfs + 同时抢显存);载完即放锁,推理并行
            with load_lock:
                import inspect
                if 'device_id' in inspect.signature(cls).parameters:
                    engine = cls(device_id=local_device, **init_kwargs)
                elif local_device is None:
                    engine = cls(**init_kwargs)
                else:
                    raise TypeError(f'{cls.__name__} 构造函数没有 device_id，不能指定 GPU 并发')
                engine._in_worker = True   # 已在子进程内:__enter__/infer 走进程内路径,不嵌套 spawn
                engine.__enter__()
            conn.send(("ready", True, None))
            try:
                while True:
                    try:
                        msg = conn.recv()
                    except EOFError:                # 父进程已关管道 → 收工
                        break
                    if msg is None:                 # 收工哨兵
                        break
                    idx, item = msg
                    try:
                        out = (idx, True, wf(engine, item))
                    except Exception as exc:  # noqa: BLE001
                        out = (idx, False, (repr(exc), traceback.format_exc()))
                    try:
                        conn.send(out)
                    except (OSError, EOFError):     # 父端已关:收工
                        break
                    except Exception as exc:  # noqa: BLE001 —— 结果不可 pickle:显式回错,不静默丢
                        conn.send((idx, False, (f"work 返回值无法跨进程传回: {exc!r}",
                                                traceback.format_exc())))
            finally:
                engine.release()
    except Exception as exc:  # noqa: BLE001 —— 加载/进入失败:报全局错误标记
        with contextlib.suppress(Exception):
            conn.send(("load_error", False, (repr(exc), traceback.format_exc())))
