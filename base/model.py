"""引擎核心:BaseModel 生命周期(载入/释放/加载锁/噪音抑制)与统一推理入口。

单次推理子进程与批量并发的实现分别在 subprocess_infer.py / concurrent.py,经 mixin 并入 BaseModel。"""

from __future__ import annotations

import abc
import contextlib
import logging
import os
import sys
import threading
import time
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any, Callable, Generic, Iterator, Optional, Self, TypeVar

logger = logging.getLogger(__name__)

from . import quiet as _quiet_mod   # 别名:infer() 有同名参数 quiet,直接叫 quiet 会被遮蔽
from .concurrent import _ConcurrentMixin
from .kernel_logging import phase_scope
from .device import best_device, reclaim_memory
from .quiet import _install_output_proxies, _SuppressTransformersNoise, _ThreadLocalStderr, _ThreadLocalStdout
from .subprocess_infer import _SubprocessInferMixin
from .weights import models_dir


_R = TypeVar("_R")


def _summarize_infer_result(result: Any) -> str:
    """推理结果的日志摘要(与原版同构)。"""
    try:
        if result is None:
            return "result=None"
        if isinstance(result, str):
            return f"result='{result.strip()}'".replace("\n", " ")   # 不截断:全文通前端,展示层自适应
        if isinstance(result, (int, float, bool)):
            return f"result={result}"
        if isinstance(result, Path):
            return f"result_path={result}"
        if isinstance(result, dict):
            parts = [f"{k}={result[k]}" for k in
                     ("path", "output", "output_path", "duration", "text") if k in result]
            return f"result_dict({', '.join(parts) if parts else f'keys={list(result)}'})"
        if isinstance(result, list):
            return f"result_list(len={len(result)})"
        return f"result_type={type(result).__name__}"
    except Exception as exc:  # noqa: BLE001
        return f"result_summary_error={exc}"


def _summarize_error(exc: BaseException) -> str:
    """失败摘要:类型 + 消息首行(压掉 traceback/换行,限长),失败日志不再只有 result=<none>。"""
    try:
        text = str(exc).strip()
    except Exception:  # noqa: BLE001  __str__ 也可能炸
        text = ""
    first = text.splitlines()[0].strip() if text else ""
    out = f"{type(exc).__name__}: {first}" if first else type(exc).__name__
    return out if len(out) <= 400 else out[:397] + "..."


class BaseModel(_SubprocessInferMixin, _ConcurrentMixin, Generic[_R], abc.ABC):
    """所有引擎的基类:统一接口、生命周期、并发规则(与原版契约一致)。

    【子类实现规则】
    1. _load_impl:模型赋给 self.model,末尾置推理模式(.eval());
    2. _infer_impl:**无状态**——禁改 self,仅局部变量;输入走参数,输出走 return;
    3. _release_resources:框架特定清理(del self.model 等),状态标记基类管;
    4. 遵守无状态规则则同实例可多线程并发 infer。
    """

    # 日志纪律:只打「开始行(什么+在哪)+ 收口行(耗时+摘要)」两条。
    # 不打周期心跳——执行/载入计时的动态显示是前端的事(SSE/任务进度),不是日志的。
    _RECLAIM_AFTER_INFER: bool = True

    # 引擎分级(宪法铁律 5「引擎按设备分级,一律不常驻」,见 docs/kernel/CONSTITUTION.md):
    # **载模型的引擎类须二选一声明**,静态执法由内核检查器负责(`./runtime/atelier-kernel --check ./kernel_boot.windows.json`)。
    # · GPU 重引擎置 HEAVY_INFERENCE=True(本进程载权重上 GPU):__enter__ 只在管线上下文内放行;
    # · CPU 轻引擎置 CPU_ONLY=True(用推理框架跑 CPU):任何域可调,**强制**独立子进程(内存完美回收)
    #   且子进程屏蔽 GPU(CUDA_VISIBLE_DEVICES="",物理上碰不到显卡),须声明 RAM_GB。
    # 只调外部服务(ollama 等)的引擎两者皆不置。
    HEAVY_INFERENCE: bool = False
    CPU_ONLY: bool = False

    # CPU_ONLY 引擎子进程的峰值常驻内存(GB,实测填)。本机与生产同机,内存是和生产任务共享的资源。
    RAM_GB: float = 0.0

    # 所有实现声明共享执行 profile。宿主仅用 AST 读取 ENV；在该 profile 的
    # 干净进程内才导入/构造实现。组合引擎跨 profile 同样走 JSON/文件引用，
    # 不传模型实例。ENV 不是“依赖冲突时才设置”的例外机制。
    ENV: str = ""

    # 单实例峰值显存需求(GB,跨其占用的所有卡合计);0=未声明/轻量,不约束并发。
    # 用途:map_concurrent 据此判能否 per-card 复制多实例——若 > 单卡容量,该实例已属
    # 模型并行(自管多卡,如 TextErase/FireRedEdit),无法在同一批卡上复制 → 显式拒绝并发。
    MODEL_PARALLEL: bool = False
    VRAM_GB: float = 0.0

    # 多阶段编排引擎:一次推理内部顺序加载多个模型阶段(如 ImageGen 的 编码→去噪→解码),
    # 各阶段自己占卡、自己校验显存;编排器本身通常不载权重(VRAM_GB=0)。
    # 约束:批量宽度恒为 1(不按卡复制)、拒绝 op='batch'(逐项批会把每个阶段重复载入 N 次)、
    # 子卡日志按调用 id 折进调用卡(前端 buildLogCards)。需要单卡多实例的由引擎内部解决。
    MULTI_STAGE: bool = False

    # 弃用标记:非空字符串 = 弃用原因。引擎仍注册、仍可调用(便于排障),但每次调用记一条 warning,
    # 且环境验收(validate_loads)默认跳过。新代码不要再用;真正下线时再移除处理器。
    DEPRECATED: str = ""

    # 单次推理是否在独立子进程里跑(故障隔离 + 完美显存回收)。None=取 HEAVY_INFERENCE
    # (重引擎默认走子进程,轻引擎进程内)。IPC 不友好的重引擎(张量返回/自带多卡子进程池)
    # 显式置 False 留进程内。子进程内的实例标 _in_worker=True 走进程内路径防递归 spawn。
    SUBPROCESS_INFER: Optional[bool] = None

    # 重引擎 opt-out 子进程(HEAVY_INFERENCE=True 且 SUBPROCESS_INFER=False)时**必填的正当理由**。
    # 见 __init_subclass__ 自审:GPU 权重引擎默认须走子进程(故障隔离+显存回收),留进程内必须有硬理由
    # (如"自带多卡子进程池,再套 spawn 会嵌套")——**不能**因"以为是轻模型/想省 spawn 开销"就塞进程内
    # (轻模型=CPU 可快跑、无 GPU 权重,即 HEAVY_INFERENCE=False)。空=未声明理由 → 自审拒绝。
    SUBPROCESS_INFER_OPTOUT: str = ""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """引擎配置自审(类定义即执法,import 期 fail-fast):**GPU 重引擎不得当轻模型塞进程内**。
        重引擎(HEAVY_INFERENCE=True)默认走子进程(故障隔离+显存回收);显式 opt-out 进程内
        (SUBPROCESS_INFER=False)必须声明 SUBPROCESS_INFER_OPTOUT 硬理由,否则=配置错误,拒绝。"""
        super().__init_subclass__(**kwargs)
        if cls.HEAVY_INFERENCE and cls.CPU_ONLY:
            raise TypeError(f"{cls.__name__} 配置错误:HEAVY_INFERENCE(GPU)与 CPU_ONLY 互斥,只能二选一")
        if cls.CPU_ONLY and not (cls.RAM_GB > 0):
            raise TypeError(f"{cls.__name__} 配置错误:CPU_ONLY 引擎须声明 RAM_GB>0(子进程峰值内存,实测填)")
        if cls.CPU_ONLY and cls.SUBPROCESS_INFER is False:
            raise TypeError(f"{cls.__name__} 配置错误:CPU_ONLY 引擎强制走子进程(内存回收 + 屏蔽 GPU),"
                            "不得置 SUBPROCESS_INFER=False")
        if (cls.HEAVY_INFERENCE and cls.SUBPROCESS_INFER is False
                and not str(getattr(cls, "SUBPROCESS_INFER_OPTOUT", "") or "").strip()):
            raise TypeError(
                f"{cls.__name__} 配置错误:重引擎(HEAVY_INFERENCE=True,载 GPU 权重)opt-out 子进程"
                f"(SUBPROCESS_INFER=False)必须声明 SUBPROCESS_INFER_OPTOUT 正当理由(如'自带多卡子进程池')。"
                f"GPU 权重引擎不是轻模型——若只想省 spawn 开销,应保持 SUBPROCESS_INFER=None(默认子进程,"
                f"故障隔离+显存回收);真正的轻模型(CPU 可快跑、无 GPU 权重)请置 HEAVY_INFERENCE=False。")
        import functools
        import inspect
        original = cls.__dict__.get('__init__')
        if original is None:
            return
        signature = inspect.signature(original)
        @functools.wraps(original)
        def initialize(self, *args, **kw):
            bound = signature.bind(self, *args, **kw)
            parameters = {k: v for k, v in bound.arguments.items() if k != 'self'}
            outer = not hasattr(self, '_engine_constructor')
            if outer:
                self._engine_constructor = parameters
            original(self, *args, **kw)
        cls.__init__ = initialize

    _LOAD_LOCKS_GUARD = threading.Lock()
    _CLASS_LOAD_LOCKS: dict[type, threading.RLock] = {}
    _DEVICE_LOAD_LOCKS: dict[str, threading.RLock] = {}

    _LOAD_QUIET_LOGGERS: tuple[str, ...] = (
        "whisperx", "faster_whisper", "whisper", "pyannote", "speechbrain",
        "transformers", "diffusers", "huggingface_hub", "silero", "torch",
        "demucs", "accelerate",
    )


    def _constructor_arguments(self):
        return getattr(self, '_engine_constructor', {})

    def __init__(self) -> None:
        self._env_session = None
        self.model: Any = None
        self.device: str = "auto"
        self.model_name: str | None = None
        self._model_source: str | None = None
        self._model_cache_path: str | None = None
        self._is_loaded = False
        self._infer_progress_hint: str = ""
        self._in_worker: bool = False   # True=本实例已在子进程内(map_concurrent/RPC worker),走进程内路径
        # 单次推理子进程模式的句柄/队列/锁/线程(None=未起/进程内;Any 因跨进程构件无静态类型)
        self._sp_proc: Any = None
        self._sp_req_q: Any = None
        self._sp_res_q: Any = None
        self._sp_log_q: Any = None
        self._sp_lock: Any = None
        self._sp_stop_log: Any = None
        self._sp_log_thread: Any = None

    # ── 环境与资源 ───────────────────────────────────────────────────────────

    @staticmethod
    def _ensure_model_cache_env() -> None:
        """模型下载缓存**强制**钉进权重根目录(models_dir),让所有引擎的权重目录唯一。

        用**强制赋值**(非 setdefault):否则环境预设的 HF_HOME/HF_HUB_CACHE/TRANSFORMERS_CACHE
        (conda/HF 环境常见)会赢,使"靠 HF env 定位权重"的引擎(speaker/overlap/text_erase…)
        脱离 checkpoints/、与显式 models_dir() 的引擎(rife/singing/…)分裂成两根。force 保证
        "权重钉死 checkpoints/"对任何环境成立。(indextts 另有 workaround:infer_v2_5 import 期
        又把 HF_HUB_CACHE 设成相对路径,故其内部还会再 force 一次,与此处不冲突。)"""
        # Also covers multiprocessing workers spawned by map_concurrent.
        from domains.engines.config.runtime_settings import initialize_model_libraries
        initialize_model_libraries()
        hf = str((models_dir() / "hf_cache").resolve())
        (models_dir() / "hf_cache").mkdir(parents=True, exist_ok=True)
        for var in ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE",
                    "TRANSFORMERS_CACHE"):
            os.environ[var] = hf
        torch_cache = models_dir() / "torch_cache"
        torch_cache.mkdir(parents=True, exist_ok=True)
        os.environ["TORCH_HOME"] = str(torch_cache.resolve())
        paddlex = models_dir() / "paddlex"
        paddlex.mkdir(parents=True, exist_ok=True)
        os.environ["PADDLE_PDX_CACHE_HOME"] = str(paddlex.resolve())

    # 拆分后实现在 base/device.py(load_local_first 等也要用,置于依赖图底层);此处保留原方法名与静态调用语义
    _reclaim_memory = staticmethod(reclaim_memory)

    _get_best_device = staticmethod(best_device)

    @classmethod
    def _get_class_load_lock(cls) -> threading.RLock:
        with BaseModel._LOAD_LOCKS_GUARD:
            lock = BaseModel._CLASS_LOAD_LOCKS.get(cls)
            if lock is None:
                lock = threading.RLock()
                BaseModel._CLASS_LOAD_LOCKS[cls] = lock
            return lock

    @staticmethod
    def _get_device_load_lock(device_key: str) -> threading.RLock:
        with BaseModel._LOAD_LOCKS_GUARD:
            lock = BaseModel._DEVICE_LOAD_LOCKS.get(device_key)
            if lock is None:
                lock = threading.RLock()
                BaseModel._DEVICE_LOAD_LOCKS[device_key] = lock
            return lock

    @staticmethod
    @contextlib.contextmanager
    def _quiet_third_party_loggers() -> Iterator[None]:
        """加载期:第三方 logger 断传播挂 NullHandler(防写已关闭的流)。"""
        saved: list[tuple[logging.Logger, bool]] = []
        null_h = logging.NullHandler()
        for name in BaseModel._LOAD_QUIET_LOGGERS:
            lg = logging.getLogger(name)
            saved.append((lg, lg.propagate))
            lg.propagate = False
            if not lg.handlers:
                lg.addHandler(null_h)
        try:
            yield
        finally:
            for lg, orig in saved:
                lg.propagate = orig
                if null_h in lg.handlers:
                    lg.removeHandler(null_h)

    # ── 生命周期 ─────────────────────────────────────────────────────────────

    def _describe_model(self) -> str:
        """可覆写:载入开始行的"载入了什么"。默认探常见模型标识属性。"""
        for attr in ("_MODEL_ID", "MODEL_ID", "_MODEL_NAME", "MODEL_NAME",
                     "model_name", "_model_name", "_model"):
            v = getattr(self, attr, None)
            if isinstance(v, str) and v.strip():
                return v.strip()
        return ""

    def load(self, device_id: Optional[str] = None) -> None:
        """加载:开始行(什么+在哪)+ 带计时/来源的收口行,两条,无心跳。"""
        eng = self.__class__.__name__
        device_label = device_id if device_id not in (None, "") else self.device
        BaseModel._ensure_model_cache_env()
        desc = self._describe_model()
        if not self.MULTI_STAGE:
            logger.info("载入开始%s → 设备=%s", f":{desc}" if desc else "", device_label, extra={'layer': "ENGINES", 'component': eng, 'phase': "load:start"})
        t0 = time.perf_counter()
        ok = False
        scope = phase_scope("load").enter()   # 载入期间的所有日志都归入这次调用的载入周期（id 由域边界补）
        tf_filter = _SuppressTransformersNoise()
        targets = list(logging.getLogger("transformers").handlers) \
            + list(logging.getLogger().handlers)
        for h in targets:
            h.addFilter(tf_filter)
        try:
            # 抑制窗口只包重活:第三方库载入时的裸 print/进度条不进终端,
            # 本引擎自己的开始/收口日志在窗口外,终端可见
            _ThreadLocalStdout.suppress()
            _ThreadLocalStderr.suppress()
            try:
                self._load_impl(device_id)
            finally:
                _ThreadLocalStdout.restore()
                _ThreadLocalStderr.restore()
            ok = True
        finally:
            scope.exit()
            for h in targets:
                with contextlib.suppress(Exception):
                    h.removeFilter(tf_filter)
            elapsed = time.perf_counter() - t0
            if not self.MULTI_STAGE:
                if not ok:
                    # 只记「载入失败」时第三方库吞掉的真因完全不可见（例：ClearVoice 缺权重时
                    # snapshot_download 被离线模式拒绝 → 裸 except → 构造“成功”但模型为空）。
                    # 原因单独记一条 ERROR，用户可见消息保持简短。
                    err = sys.exc_info()[1]
                    if err is not None:
                        logger.error("载入失败原因 %s: %r", eng, err, extra={'layer': "ENGINES", 'component': eng, 'phase': "load:fail"})
                logger.info("%s,耗时 %.2f 秒 device=%s source=%s cache=%s", "载入完成" if ok else "载入失败", elapsed, device_label, self._model_source or "unset", self._model_cache_path or "unset", extra={'layer': "ENGINES", 'component': eng, 'phase': "load:finish" if ok else "load:fail"})

    @abc.abstractmethod
    def _load_impl(self, device_id: Optional[str] = None) -> None:
        """子类实现实际加载。必须赋值 self.model 并置推理模式。"""

    def __enter__(self) -> Self:
        if self._is_loaded:
            return self
        if self.ENV and (not self._in_worker or os.environ.get('ATELIER_ENGINE_PROFILE') != self.ENV):
            from domains.engines.execution.worker_client import WorkerSession
            from domains.engines.execution.worker_context import SETTINGS, relay_event
            from domains.engines.execution.message_data import EngineData
            from .gates import _current_cancel
            from domains.engines.environments.profiles import PROJECT_ROOT
            # The constructor parameters are captured by the clean cross-profile factory.
            session = WorkerSession(self.ENV, cpu_only=self.CPU_ONLY,
                cancelled=_current_cancel()[0] or (lambda: False),
                on_event=relay_event)
            codec = EngineData(PROJECT_ROOT / 'engine-artifacts', PROJECT_ROOT / 'pipelines-artifacts')
            try:
                result = session.request('open', engine=type(self).__name__,
                    init=codec.encode(self._constructor_arguments()), settings=SETTINGS)
            except BaseException:
                session.close()
                raise
            self._env_session = session
            self._is_loaded = True
            self._model_source = result['model_source']
            self.device = result['device']
            return self
        # 重引擎单次推理在**独立子进程**里跑(故障隔离 + 完美显存回收);已在子进程内
        # (_in_worker:map_concurrent worker / 本模式 RPC 子进程)则进程内直载,防递归 spawn。
        if self._subprocess_enabled() and not self._in_worker:
            self._enter_subprocess()
            return self
        try:
            _install_output_proxies()
            BaseModel._ensure_model_cache_env()
            device = ("cpu" if self.CPU_ONLY
                      else self._get_best_device() if self.device in (None, "", "auto")
                      else self.device)
            # Recheck shared GPU memory immediately before the weight loader.
            if self.HEAVY_INFERENCE and str(device).startswith('cuda') and self.VRAM_GB > 0:
                from .device import _gpu_free_mb, _visible_physical
                free = _gpu_free_mb()
                if free is None:
                    raise RuntimeError('无法探测实际空闲显存，拒绝加载 GPU 模型')
                visible = _visible_physical()

                def physical(index: int) -> int:
                    # 子进程被 CUDA_VISIBLE_DEVICES 钉住时，torch 的本地下标 != nvidia-smi 物理下标
                    return visible[index] if visible is not None and 0 <= index < len(visible) else index

                ids = getattr(self, 'device_ids', None)
                if ids is not None:
                    available = sum(free.get(physical(int(i)), 0) for i in ids)
                elif self.MODEL_PARALLEL or self.MULTI_STAGE:
                    available = sum(free.get(i, 0) for i in (visible if visible is not None else free))
                else:
                    index = int(str(device).split(':')[1])
                    available = free.get(physical(index), 0)
                if available < self.VRAM_GB * 1024:
                    raise RuntimeError(f'实际空闲显存 {available} MiB 小于 {type(self).__name__} 需求 {self.VRAM_GB} GiB')
            with type(self)._get_class_load_lock():
                with BaseModel._get_device_load_lock(str(device)):
                    self.device = str(device)
                    # stdout 抑制窗口在 load() 内只包 _load_impl:
                    # 开始/收口两行日志必须到终端(此前包整个 load 把它们也吞了)
                    with BaseModel._quiet_third_party_loggers():
                        self.load(device_id=self.device)
            self._is_loaded = True
        except Exception as e:
            self._release_resources()
            raise RuntimeError(f"Model load failed: {e}") from e
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self.release()
        return False

    def __del__(self) -> None:
        self.release()

    def unload(self) -> None:
        self.release()

    def release(self) -> None:
        """幂等释放(与原版一致):清资源 → 归零状态 → 统一回收内存。

        子进程模式:杀子进程即整块回收其显存(不必逐资源清),父进程只拆队列/线程。
        """
        session = getattr(self, '_env_session', None)
        if session is not None:
            self._env_session = None
            try:
                session.finish()
            finally:
                self._is_loaded = False
            return
        if getattr(self, '_sp_proc', None) is not None:
            self._sp_teardown()
            self._is_loaded = False
            return
        if getattr(self, '_is_loaded', False):
            self._release_resources()
            self._is_loaded = False
            self.model = None
            self._reclaim_memory()

    # 单次推理子进程方法 → base/subprocess_infer.py(_SubprocessInferMixin)
    # 批量并发 map_concurrent → base/concurrent.py(_ConcurrentMixin)

    def _release_resources(self) -> None:
        """子类重写:del self.model / empty_cache 等。基类管状态标记。"""

    def _get_inference_context(self) -> AbstractContextManager:
        """PyTorch 子类可重写为 torch.no_grad();默认 nullcontext。

        返回类型注解成"任意上下文管理器"(而非默认实现的具体 nullcontext)——本方法是
        多态扩展点,子类返回 torch.no_grad()/inference_mode() 均合规,不触发 override 类型告警。
        """
        return nullcontext()

    def _format_infer_result_summary(self, result: Any, *, args: tuple,
                                     kwargs: dict) -> str:
        """可覆写:为"执行完成"日志提供引擎级结果摘要。"""
        return _summarize_infer_result(result)

    # ── 推理 ─────────────────────────────────────────────────────────────────

    def _describe_infer(self, args: tuple, kwargs: dict) -> str:
        """可覆写:执行开始行的"执行什么"。给入参摘要。

        **不做字符截断**:日志全量通到前端(卡片自适应长文本),截断的活归展示层,
        源头留全文——源头截了就永久看不到全貌。仍限"个数"(前 2 位置参 + 前 4 关键字、
        容器只列前几项):那是控噪声、不是丢内容。Path 显示真实路径(排障要落盘位置)。"""
        parts: list[str] = []
        for a in args[:2]:
            if isinstance(a, str):
                parts.append(a)
            elif isinstance(a, (int, float, bool)):
                parts.append(str(a))
            elif isinstance(a, Path):
                parts.append(str(a))
            elif isinstance(a, (list, tuple, set)):
                parts.append(f"{type(a).__name__}[{len(a)}]")
            elif isinstance(a, dict):
                parts.append(f"dict({', '.join(str(x) for x in list(a)[:4])})")   # 键未必是 str(如整数键)
            else:
                parts.append(type(a).__name__)
        for k, v in list(kwargs.items())[:4]:
            if isinstance(v, str):
                parts.append(f"{k}={v}")
            elif isinstance(v, (int, float, bool)) or v is None:
                parts.append(f"{k}={v}")
            elif isinstance(v, Path):
                parts.append(f"{k}={v}")
            elif isinstance(v, (list, tuple, set)):
                parts.append(f"{k}[{len(v)}]")
            elif isinstance(v, dict):
                parts.append(f"{k}{{{', '.join(str(x) for x in list(v)[:4])}}}")   # 键未必是 str(如整数键)
            else:
                parts.append(f"{k}=<{type(v).__name__}>")
        return " ".join(parts)

    def infer(self, *args: Any, suppress_logs: bool = True, quiet: bool = False,
              cancelled: Optional[Callable[[], bool]] = None, **kwargs: Any) -> _R:
        """统一推理入口:开始行(执行什么+在哪)+ 带计时/摘要的收口行,两条,
        无心跳;推理后按 _RECLAIM_AFTER_INFER 回收缓存。

        ``quiet=True``:跳过逐次 start/finish 生命周期行——供**紧循环批量调用**(如 S03
        声纹纠错逐段算嵌入,几十上百次 ×0.05s)用,避免刷爆 hub_logs;调用方自行发
        一条 ``logger.progress`` live 进度 + 一条汇总即可。回收/上下文等行为不变。"""
        if not self._is_loaded:
            raise RuntimeError("Model is not loaded. Use 'with' statement.")
        # 子进程模式:参数送子进程内跑真 infer(其 start/finish 日志经队列中继回来);
        # 子进程内本身(_in_worker)则直跑,不再转发(否则递归)。
        if self._sp_proc is not None and not self._in_worker:
            return self._rpc_infer(args, kwargs, quiet, suppress_logs, cancelled)
        if self._env_session is not None:
            from domains.engines.execution.message_data import EngineData
            from domains.engines.environments.profiles import PROJECT_ROOT
            codec = EngineData(PROJECT_ROOT / 'engine-artifacts', PROJECT_ROOT / 'pipelines-artifacts')
            return codec.decode(self._env_session.request('infer', args=codec.encode(args),
                kwargs=codec.encode(dict(kwargs, quiet=quiet, suppress_logs=suppress_logs))))
        eng = self.__class__.__name__
        desc = self._describe_infer(args, kwargs)
        if not quiet and not self.MULTI_STAGE:
            logger.info("执行开始%s @ %s", f":{desc}" if desc else "", self.device or "cpu", extra={'layer': "ENGINES", 'component': eng, 'phase': "infer:start"})
        t0 = time.perf_counter()
        summary = "result=<none>"
        ok = False
        error = ""
        scope = phase_scope("infer").enter()   # 执行期间的所有日志都归入这次调用的执行周期（id 由域边界补）
        try:
            if suppress_logs and _quiet_mod._PROXIES_INSTALLED:
                _ThreadLocalStdout.suppress()
                _ThreadLocalStderr.suppress()
                try:
                    with self._get_inference_context():
                        result = self._infer_impl(*args, **kwargs)
                finally:
                    _ThreadLocalStdout.restore()
                    _ThreadLocalStderr.restore()
            else:
                with self._get_inference_context():
                    result = self._infer_impl(*args, **kwargs)
            try:
                summary = self._format_infer_result_summary(
                    result, args=args, kwargs=kwargs)
            except Exception:  # noqa: BLE001
                summary = _summarize_infer_result(result)
            ok = True
            return result
        except BaseException as exc:   # noqa: BLE001  失败/取消都要在日志里留下原因(否则只剩 result=<none>)
            error = _summarize_error(exc)
            raise
        finally:
            scope.exit()
            self._infer_progress_hint = ""
            elapsed = time.perf_counter() - t0
            if not quiet and not self.MULTI_STAGE:
                if ok:
                    logger.info("执行完成,耗时 %.2f 秒 %s", elapsed, summary, extra={'layer': "ENGINES", 'component': eng, 'phase': "infer:finish"})
                else:
                    logger.error("执行失败,耗时 %.2f 秒 error=%s", elapsed, error or "未知中断", extra={'layer': "ENGINES", 'component': eng, 'phase': "infer:fail"})
            if self._RECLAIM_AFTER_INFER:
                with contextlib.suppress(Exception):
                    self._reclaim_memory()

    @abc.abstractmethod
    def _infer_impl(self, *args: Any, **kwargs: Any) -> _R:
        """具体推理逻辑。【强制】无状态:禁改 self,仅局部变量。"""
