import abc
import gc
import io
import logging
import os
import sys
import threading
import time
import uuid
import warnings
import contextlib
from contextlib import nullcontext
from enum import Enum
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Generic, Iterator, Optional, Self, TypeVar

_R = TypeVar("_R")

from src.common import logger
from src.common.logger import finalize_console_refresh_line

logging.basicConfig(level=logging.CRITICAL, force=True)
# 确保引擎模块被 import 时日志已初始化（服务器通过 lifespan 调用，独立脚本也能正常输出）。
# setup() 内部有 _configured 保护，重复调用幂等无副作用。
logger.setup()
warnings.filterwarnings("ignore")


# 无论线程是否设置了 suppress，始终丢弃包含这些子串的 print() 输出。
# 用途：第三方库在内部新线程里触发的 print，无法通过线程局部 suppress 拦截。
_GLOBAL_SUPPRESS_SUBSTRINGS: tuple[str, ...] = (
    "Using cache found in",   # torch.hub 懒加载 silero-vad 时的缓存提示
)


class _ThreadLocalStdout(io.RawIOBase):
    """线程局部 stdout 代理：通过 threading.local 实现各线程独立的静默控制。

    安装后 sys.stdout 指向本对象；每个线程可独立调用 suppress()/restore() 而不影响其他线程。
    写入时转发至原始 stdout，除非当前线程已设置 suppress 标志。
    """

    _local: threading.local = threading.local()

    def __init__(self, real_stdout: Any) -> None:
        self._real = real_stdout

    def write(self, data: str | bytes) -> int:  # type: ignore[override]
        if isinstance(data, str):
            for _pat in _GLOBAL_SUPPRESS_SUBSTRINGS:
                if _pat in data:
                    return len(data)
        if getattr(self._local, "suppressed", False):
            return len(data) if isinstance(data, str) else len(data)
        return self._real.write(data)

    def flush(self) -> None:
        if not getattr(self._local, "suppressed", False):
            self._real.flush()

    def fileno(self) -> int:
        return self._real.fileno()

    def isatty(self) -> bool:
        return self._real.isatty()

    def readable(self) -> bool:
        return False

    def writable(self) -> bool:
        return True

    @classmethod
    def suppress(cls) -> None:
        cls._local.suppressed = True

    @classmethod
    def restore(cls) -> None:
        cls._local.suppressed = False


_THREAD_LOCAL_STDOUT: _ThreadLocalStdout | None = None


class _ThreadLocalStderr(_ThreadLocalStdout):
    """线程局部 stderr 代理，与 _ThreadLocalStdout 同款逻辑。"""
    _local: threading.local = threading.local()


_THREAD_LOCAL_STDERR: _ThreadLocalStderr | None = None


def _install_thread_local_stdout() -> None:
    """将 sys.stdout/stderr 替换为线程局部代理（幂等）。"""
    global _THREAD_LOCAL_STDOUT, _THREAD_LOCAL_STDERR
    if _THREAD_LOCAL_STDOUT is None:
        _THREAD_LOCAL_STDOUT = _ThreadLocalStdout(sys.stdout)
        sys.stdout = _THREAD_LOCAL_STDOUT
    if _THREAD_LOCAL_STDERR is None:
        _THREAD_LOCAL_STDERR = _ThreadLocalStderr(sys.stderr)
        sys.stderr = _THREAD_LOCAL_STDERR

class _SuppressTransformersPastKeyValuesTupleLog(logging.Filter):
    """HF GPT2 等使用 logger.warning_once() 提示 tuple past_key_values，不走 warnings 模块。"""

    def filter(self, record: logging.LogRecord) -> bool:  # noqa: A003
        try:
            msg = record.getMessage()
        except Exception:  # noqa: BLE001
            return True
        if "past_key_values" in msg and "deprecated" in msg and "Passing a tuple of" in msg:
            return False
        return True


_install_thread_local_stdout()


class DeviceType(Enum):
    """设备类型枚举，用于适配各种模型的设备参数。"""
    CPU = "cpu"
    CUDA = "cuda"
    METAL = "mps"  # Apple Metal Performance Shaders

    def __str__(self) -> str:
        return self.value


_F = TypeVar("_F", bound=Callable[..., Any])


def timed_infer_call(run_impl: _F) -> _F:
    """包装一次 infer：单行刷新已运行秒数（统一走 logger 刷新行机制）。"""

    @wraps(run_impl)
    def wrapper(self: "BaseModel", *args: Any, suppress_logs: bool = True, **kwargs: Any) -> Any:
        if not self._is_loaded:
            raise RuntimeError("Model is not loaded. Use 'with' statement.")

        _eng = self.__class__.__name__
        local_label = f"{_eng}.infer"
        _impl = getattr(type(self), "_infer_impl", None)
        if callable(_impl):
            _code = _impl.__code__
            infer_path, infer_line = _code.co_filename, _code.co_firstlineno
        else:
            infer_path, infer_line = __file__, 0
        local_refresh = max(0.0, float(getattr(self, "_INFER_PROGRESS_REFRESH_SEC", 0.3)))
        local_t0 = time.perf_counter()
        local_stop = threading.Event()
        local_slot = f"infer_{id(self)}"  # 心跳线程与完成行共用同一 slot
        # span:开始行/完成行的配对键(slot 会被同实例多次 infer 复用,须另发唯一值)。
        # 开始行仅广播一次(入库+SSE);心跳只留终端;前端"进行中"卡自计时,收到同 span 完成行即覆盖。
        local_span = uuid.uuid4().hex[:12]
        logger.info(
            "执行开始", layer="MODEL", component=_eng,
            console_line_refresh=True, console_refresh_slot=local_slot,   # 终端:入刷新槽,立刻被心跳覆盖
            console_refresh_final=True,                                    # 入库+推流(供前端起"进行中"卡)
            extra={"span": local_span, "phase": "start", "kind": "infer"},
        )

        def _progress_line() -> None:
            while True:
                if local_stop.is_set():
                    break
                local_elapsed = time.perf_counter() - local_t0
                _hint = getattr(self, "_infer_progress_hint", "")
                try:
                    logger.info(
                        "进行中 %8.1f 秒%s",
                        local_elapsed,
                        f" {_hint}" if _hint else "",
                        layer="MODEL",
                        component=_eng,
                        console_line_refresh=True,
                        console_refresh_slot=local_slot,
                    )
                except Exception:
                    pass
                if local_stop.wait(local_refresh):
                    break

        local_hb: threading.Thread | None = None
        local_result_summary = "result=<none>"
        if local_refresh > 0:
            local_hb = threading.Thread(target=_progress_line, daemon=True)
            local_hb.start()

        tf_log_filter = _SuppressTransformersPastKeyValuesTupleLog()
        tf_handlers: list[tuple[logging.Handler, logging.Filter]] = []
        try:
            try:
                import transformers.utils.logging as _tf_logging  # noqa: PLC0415

                _tf_logging.get_logger()
            except Exception:  # noqa: BLE001
                pass
            for _h in list(logging.getLogger("transformers").handlers) + list(logging.getLogger().handlers):
                _h.addFilter(tf_log_filter)
                tf_handlers.append((_h, tf_log_filter))
            local_result = run_impl(self, *args, suppress_logs=suppress_logs, **kwargs)
            try:
                local_result_summary = self._format_infer_result_summary(
                    local_result,
                    args=args,
                    kwargs=kwargs,
                )
            except Exception:
                local_result_summary = _summarize_infer_result(local_result)
            return local_result
        finally:
            for _target, _f in tf_handlers:
                try:
                    _target.removeFilter(_f)
                except Exception:  # noqa: BLE001
                    pass
            local_stop.set()
            if local_hb is not None:
                local_hb.join(timeout=2.0)
            self._infer_progress_hint = ""
            local_elapsed = time.perf_counter() - local_t0
            logger.info(
                "执行完成，耗时 %.2f 秒 %s",
                local_elapsed,
                local_result_summary,
                layer="MODEL",
                component=_eng,
                console_line_refresh=True,
                console_refresh_slot=local_slot,
                console_refresh_final=True,   # 收口行(带计时结果)落盘入库;心跳中间行仍仅终端
                extra={"span": local_span, "phase": "end", "kind": "infer"},   # 前端按 span 覆盖"进行中"卡
            )
            finalize_console_refresh_line(slot=local_slot)
            # 每次推理后回收无用缓存(中间张量/缓冲/CUDA 碎片/glibc 堆),避免「一次载入连续推理
            # 几百次」时累积。此时 _infer_impl 的局部中间产物已出栈,返回值 local_result 仍被持有不受影响。
            # 引擎可设类属性 _RECLAIM_AFTER_INFER=False 关闭(对超高频小推理省开销)。
            if getattr(self, "_RECLAIM_AFTER_INFER", True):
                try:
                    self._reclaim_memory()
                except Exception:  # noqa: BLE001
                    pass

    return wrapper  # type: ignore[return-value]


def timed_load_call(run_impl: Callable[..., Any]) -> Callable[..., Any]:
    """包装一次 `load`：单行刷新已载入秒数（机制同 ``timed_infer_call``）。"""

    @wraps(run_impl)
    def wrapper(self: "BaseModel", device_id: Optional[str] = None) -> None:
        _eng = self.__class__.__name__
        local_device_label = device_id if device_id not in (None, "") else getattr(self, "device", None)
        _impl = getattr(type(self), "_load_impl", None)
        if callable(_impl):
            _code = _impl.__code__
            load_path, load_line = _code.co_filename, _code.co_firstlineno
        else:
            load_path, load_line = __file__, 0
        local_refresh = max(0.0, float(getattr(self, "_LOAD_PROGRESS_REFRESH_SEC", 0.3)))
        local_t0 = time.perf_counter()
        local_stop = threading.Event()
        local_slot = f"load_{id(self)}"  # 心跳线程与完成行共用同一 slot
        local_span = uuid.uuid4().hex[:12]   # 开始/完成行配对键(前端"载入中"卡自计时→完成覆盖)
        logger.info(
            "载入开始 设备=%s", local_device_label, layer="MODEL", component=_eng,
            console_line_refresh=True, console_refresh_slot=local_slot,
            console_refresh_final=True,
            extra={"span": local_span, "phase": "start", "kind": "load"},
        )

        def _progress_line() -> None:
            while True:
                if local_stop.is_set():
                    break
                local_elapsed = time.perf_counter() - local_t0
                try:
                    logger.info(
                        "载入中 %8.1f 秒 设备=%s",
                        local_elapsed,
                        local_device_label,
                        layer="MODEL",
                        component=_eng,
                        console_line_refresh=True,
                        console_refresh_slot=local_slot,
                    )
                except Exception:
                    pass
                if local_stop.wait(local_refresh):
                    break

        local_hb: threading.Thread | None = None
        if local_refresh > 0:
            local_hb = threading.Thread(target=_progress_line, daemon=True)
            local_hb.start()

        tf_log_filter = _SuppressTransformersPastKeyValuesTupleLog()
        tf_handlers: list[tuple[logging.Handler, logging.Filter]] = []
        _load_ok = False
        try:
            try:
                import transformers.utils.logging as _tf_logging  # noqa: PLC0415

                _tf_logging.get_logger()
            except Exception:  # noqa: BLE001
                pass
            for _h in list(logging.getLogger("transformers").handlers) + list(logging.getLogger().handlers):
                _h.addFilter(tf_log_filter)
                tf_handlers.append((_h, tf_log_filter))
            result = run_impl(self, device_id)
            _load_ok = True
            return result
        finally:
            for _target, _f in tf_handlers:
                try:
                    _target.removeFilter(_f)
                except Exception:  # noqa: BLE001
                    pass
            local_stop.set()
            if local_hb is not None:
                local_hb.join(timeout=2.0)
            local_elapsed = time.perf_counter() - local_t0
            local_model_source = self._describe_model_source()
            local_model_cache = self._describe_model_cache_path()
            _status = "载入完成" if _load_ok else "载入失败"
            logger.info(
                "%s，耗时 %.2f 秒 device=%s source=%s cache=%s",
                _status,
                local_elapsed,
                local_device_label,
                local_model_source,
                local_model_cache,
                layer="MODEL",
                component=_eng,
                console_line_refresh=True,
                console_refresh_slot=local_slot,
                console_refresh_final=True,   # 收口行(载入完成/失败+耗时)落盘入库
                extra={"span": local_span, "phase": "end", "kind": "load"},
            )
            finalize_console_refresh_line(slot=local_slot)

    return wrapper


def _summarize_infer_result(result: Any) -> str:
    """生成推理结果的日志摘要字符串（完整内容，不在此做长度截断）。"""
    try:
        if result is None:
            return "result=None"
        if isinstance(result, str):
            text = result.strip().replace("\n", " ")
            return f"result='{text}'"
        if isinstance(result, (int, float, bool)):
            return f"result={result}"
        if isinstance(result, Path):
            return f"result_path={result}"
        if isinstance(result, dict):
            keys = list(result.keys())
            preferred_keys = ("path", "output", "output_path", "duration", "text")
            brief_parts: list[str] = []
            for key in preferred_keys:
                if key in result:
                    val = result[key]
                    sval = str(val).replace("\n", " ")
                    brief_parts.append(f"{key}={sval}")
            if not brief_parts:
                brief_parts.append(f"keys={keys}")
            return f"result_dict({', '.join(brief_parts)})"
        if isinstance(result, list):
            return f"result_list(len={len(result)})"
        return f"result_type={type(result).__name__}"
    except Exception as exc:  # noqa: BLE001
        return f"result_summary_error={exc}"


class BaseModel(Generic[_R], abc.ABC):
    """所有模型的基类，定义统一接口、生命周期管理与并发调用方式。
    【子类实现规则】（必须严格遵守以保证并发安全）
    1. 加载期 (_load_impl)：
       - 由公共方法 ``load`` 统一套 ``timed_load_call``；子类实现 ``_load_impl``
       - 必须将加载的模型实例赋值给 self.model
       - 必须在末尾将模型设为推理/评估模式（如 PyTorch 的 .eval()）
    2. 推理期 (_infer_impl)：
       - 必须保持无状态：绝对禁止修改 self.xxx，所有数据仅使用局部变量
       - 必须通过参数接收输入，通过 return 返回结果
       - 若框架需特殊上下文（如 PyTorch），请重写 _get_inference_context()
    3. 资源释放 (_release_resources)：
       - 重写此方法执行框架特定的清理（如 del self.model, 清空显存等）
       - 基类已处理状态标记，无需在此重置 _is_loaded
    4. 线程安全：
       - 只要遵守无状态规则，同一实例可被多线程安全并发调用 infer()
    """
    # infer / load 单行计时刷新周期（秒）。0 表示不刷行，仅结束时一行 done。
    _INFER_PROGRESS_REFRESH_SEC: float = 0.1
    _LOAD_PROGRESS_REFRESH_SEC: float = 0.1
    # 加载期并发控制：只串行化 load，不影响 infer 并发。
    _LOAD_LOCKS_GUARD = threading.Lock()
    _CLASS_LOAD_LOCKS: dict[type, threading.RLock] = {}
    _DEVICE_LOAD_LOCKS: dict[str, threading.RLock] = {}

    @staticmethod
    def _ensure_model_cache_env() -> None:
        """统一模型下载缓存目录，避免权重散落到用户目录。"""
        hf_cache_root = Path("checkpoints") / "hf_cache"
        hf_cache_root.mkdir(parents=True, exist_ok=True)
        hf_cache_root_abs = str(hf_cache_root.resolve())
        os.environ.setdefault("HF_HOME", hf_cache_root_abs)
        os.environ.setdefault("HF_HUB_CACHE", hf_cache_root_abs)
        os.environ.setdefault("HUGGINGFACE_HUB_CACHE", hf_cache_root_abs)
        os.environ.setdefault("TRANSFORMERS_CACHE", hf_cache_root_abs)

        torch_cache_root = Path("checkpoints") / "torch_cache"
        torch_cache_root.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("TORCH_HOME", str(torch_cache_root.resolve()))

        # PaddleX(PaddleOCR 3.x 后端)官方模型缓存：落到 checkpoints/paddlex/official_models
        paddlex_cache_root = Path("checkpoints") / "paddlex"
        paddlex_cache_root.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(paddlex_cache_root.resolve()))

    @staticmethod
    def _reclaim_memory() -> None:
        """回收无用缓存:Python 垃圾 + CUDA 缓存块 + glibc 堆,统一还给驱动/内核。

        **每次推理后**与**卸载时**都调用:避免「一次载入、连续推理几百次」(如 TTS 逐句配音)时,
        推理中间数据(张量/解码缓冲/CUDA 碎片/glibc 堆)在循环内一路累积到该引擎退出才释放。
        局部 import:base 不强依赖 torch(API/ollama 类引擎无 torch),缺失或无 CUDA 则静默跳过。
        """
        import gc
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
        try:
            import ctypes
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:  # noqa: BLE001
            pass

    def __init__(self):
        self.model = None
        # 默认使用自动选卡；在真正加载前（__enter__）再解析为具体设备。
        self.device = "auto"
        self.model_name = None
        # 引擎可在 _load_impl 成功后显式写入，供统一日志输出。
        self._model_source: str | None = None
        self._model_cache_path: str | None = None
        self._is_loaded = False
        # 推理期进度提示，由子类 step callback 写入，心跳线程读取追加到刷新行。
        self._infer_progress_hint: str = ""

    def _format_infer_result_summary(
        self,
        result: Any,
        *,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> str:
        """可覆写：为“执行完成”日志提供引擎级结果摘要。"""
        return _summarize_infer_result(result)

    def _describe_model_source(self) -> str:
        """仅返回引擎显式上报的模型来源。"""
        return str(self._model_source) if self._model_source else "unset"

    def _describe_model_cache_path(self) -> str:
        """仅返回引擎显式上报的模型缓存目录。"""
        return str(self._model_cache_path) if self._model_cache_path else "unset"

    @staticmethod
    def _describe_model_device(model: Any) -> str:
        """尽量从不同框架模型对象中提取设备信息，便于定位设备覆盖问题。"""
        if model is None:
            return "unknown:none"

        local_parts: list[str] = []
        local_direct_device = getattr(model, "device", None)
        if local_direct_device is not None:
            local_parts.append(f"model.device={local_direct_device}")

        local_hf_map = getattr(model, "hf_device_map", None)
        if local_hf_map is not None:
            local_parts.append(f"hf_device_map={local_hf_map}")

        try:
            import torch  # noqa: PLC0415

            if isinstance(model, torch.nn.Module):
                local_param = next(model.parameters(), None)
                if local_param is not None:
                    local_parts.append(f"first_param.device={local_param.device}")
        except Exception:
            pass

        if not local_parts:
            local_parts.append(f"type={type(model).__name__}")
        return "; ".join(local_parts)

    @classmethod
    def _get_class_load_lock(cls) -> threading.RLock:
        with BaseModel._LOAD_LOCKS_GUARD:
            local_lock = BaseModel._CLASS_LOAD_LOCKS.get(cls)
            if local_lock is None:
                local_lock = threading.RLock()
                BaseModel._CLASS_LOAD_LOCKS[cls] = local_lock
            return local_lock

    @staticmethod
    def _get_device_load_lock(device_key: str) -> threading.RLock:
        with BaseModel._LOAD_LOCKS_GUARD:
            local_lock = BaseModel._DEVICE_LOAD_LOCKS.get(device_key)
            if local_lock is None:
                local_lock = threading.RLock()
                BaseModel._DEVICE_LOAD_LOCKS[device_key] = local_lock
            return local_lock

    @staticmethod
    def _get_best_device(device_id: Optional[int] = None) -> str:
        """自动选择最优的推理设备。

        Args:
            device_id: 指定的设备 ID（None=自动选最优GPU, 0/1/...=指定GPU, -1=CPU）

        Returns:
            设备字符串，例如 "cuda:0" 或 "cpu"

        Raises:
            ValueError: 如果 device_id 超出有效范围
        """
        try:
            import torch

            # 如果明确指定使用 CPU
            if device_id == -1:
                return "cpu"

            # 如果指定了具体的 GPU
            if device_id is not None and device_id >= 0:
                if not torch.cuda.is_available():
                    raise ValueError(f"GPU requested (device_id={device_id}) but no CUDA device available")
                if device_id >= torch.cuda.device_count():
                    raise ValueError(
                        f"Invalid device_id={device_id}. Available GPUs: {torch.cuda.device_count()}"
                    )
                return f"cuda:{device_id}"

            # 自动选择：优先 GPU，选择真实显存最多的
            if torch.cuda.is_available():
                local_best_device_id = 0
                local_max_memory = 0

                try:
                    # 尝试使用 nvidia-smi 获取真实显存
                    import subprocess
                    local_result = subprocess.run(
                        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                        capture_output=True,
                        text=True,
                        timeout=5
                    )
                    if local_result.returncode == 0:
                        local_memory_values = [int(x.strip()) for x in local_result.stdout.strip().split('\n')]
                        for local_i, local_mem_mb in enumerate(local_memory_values):
                            if local_mem_mb > local_max_memory:
                                local_max_memory = local_mem_mb
                                local_best_device_id = local_i
                        return f"cuda:{local_best_device_id}"
                except Exception:
                    # nvidia-smi 不可用，回退到 PyTorch 方法
                    pass

                # 回退方案：使用 PyTorch 的显存信息
                for local_i in range(torch.cuda.device_count()):
                    local_mem = torch.cuda.mem_get_info(local_i)[0]
                    if local_mem > local_max_memory:
                        local_max_memory = local_mem
                        local_best_device_id = local_i

                return f"cuda:{local_best_device_id}"

            # 没有 GPU，使用 CPU
            return "cpu"

        except ImportError:
            # 没有 PyTorch，使用 CPU
            return "cpu"

    @timed_load_call
    def load(self, device_id: Optional[str] = None) -> None:
        """加载模型资源（含与 infer 一致的 stderr 计时行）。"""
        BaseModel._ensure_model_cache_env()   # 直调 load()（不走 with）也保证模型缓存指向 checkpoints/hf_cache
        self._load_impl(device_id)

    @abc.abstractmethod
    def _load_impl(self, device_id: Optional[str] = None) -> None:
        """子类实现实际加载逻辑。参见类文档「加载期」约束。"""

    # 引擎加载期需要静默的第三方 logger 名称前缀
    # 这些库使用标准 logging，在后台线程中写入已关闭的 stream 会触发 ValueError
    _LOAD_QUIET_LOGGERS: tuple[str, ...] = (
        "whisperx", "faster_whisper", "whisper",
        "pyannote", "speechbrain",
        "transformers", "diffusers", "huggingface_hub",
        "silero", "torch", "demucs",
        "accelerate",
    )

    @staticmethod
    @contextlib.contextmanager
    def _quiet_third_party_loggers() -> Iterator[None]:
        """加载期：将第三方库 logger 的 propagate 设为 False 并挂 NullHandler，
        防止它们向可能已关闭的 stream 写入（在后台线程中常见）。"""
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
            for lg, orig_propagate in saved:
                lg.propagate = orig_propagate
                if null_h in lg.handlers:
                    lg.removeHandler(null_h)

    def __enter__(self) -> Self:
        if not self._is_loaded:
            try:
                BaseModel._ensure_model_cache_env()
                local_device = (
                    self._get_best_device()
                    if self.device in (None, "", "auto")
                    else self.device
                )
                local_class_lock = type(self)._get_class_load_lock()
                local_device_lock = BaseModel._get_device_load_lock(str(local_device))
                with local_class_lock:
                    with local_device_lock:
                        self.device = str(local_device)
                        if _THREAD_LOCAL_STDOUT is not None:
                            _ThreadLocalStdout.suppress()
                        if _THREAD_LOCAL_STDERR is not None:
                            _ThreadLocalStderr.suppress()
                        try:
                            with BaseModel._quiet_third_party_loggers():
                                self.load(device_id=local_device)
                        finally:
                            if _THREAD_LOCAL_STDOUT is not None:
                                _ThreadLocalStdout.restore()
                            if _THREAD_LOCAL_STDERR is not None:
                                _ThreadLocalStderr.restore()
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
        """幂等释放：多次调用不会报错"""
        if self._is_loaded:
            self._release_resources()
            self._is_loaded = False
            self.model = None
            # 统一回收:gc + 归还 GPU 缓存 + malloc_trim 把 glibc 堆还给内核。
            # (即使子类 _release_resources 漏调 empty_cache 也兜底;glibc 默认把 free 内存留在
            #  arena 复用致 RSS 只升不降,7×24 多模型轮转下会累积,malloc_trim 强制收缩。)
            self._reclaim_memory()

    def _release_resources(self) -> None:
        """子类重写此方法执行具体的清理操作。
        示例：del self.model; torch.cuda.empty_cache()
        """
        pass
    def _get_inference_context(self):
        """钩子方法：返回推理时的上下文管理器。
        PyTorch 子类可重写为 return torch.no_grad()
        其他框架保持默认 nullcontext 即可。
        """
        return nullcontext()
    @timed_infer_call
    def infer(self, *args, suppress_logs: bool = True, **kwargs) -> _R:
        """统一推理入口。自动应用子类提供的推理上下文。"""
        if suppress_logs and _THREAD_LOCAL_STDOUT is not None:
            _ThreadLocalStdout.suppress()
            if _THREAD_LOCAL_STDERR is not None:
                _ThreadLocalStderr.suppress()
            try:
                with self._get_inference_context():
                    return self._infer_impl(*args, **kwargs)
            finally:
                _ThreadLocalStdout.restore()
                if _THREAD_LOCAL_STDERR is not None:
                    _ThreadLocalStderr.restore()
        else:
            with self._get_inference_context():
                return self._infer_impl(*args, **kwargs)
    
    @abc.abstractmethod
    def _infer_impl(self, *args, **kwargs) -> _R:
        """具体的推理逻辑，子类必须实现。
        【强制】保持无状态，禁止修改 self 属性，仅使用局部变量。
        """
        pass