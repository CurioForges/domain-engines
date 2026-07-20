"""引擎基类(瘦身移植)—— 原 src/engines/base.py 的语义保留版。

保(语义与原版一致,子类只换 import 即可移植):
  · 生命周期契约:``_load_impl`` / ``_infer_impl`` / ``_release_resources`` /
    ``_get_inference_context``;``with Engine() as e: e.infer(...)``;幂等 release
  · 推理无状态军规(禁改 self,同实例多线程并发安全)
  · 设备自选:nvidia-smi 真实空闲显存 → torch 回退 → cpu;加载锁(类锁+设备锁,
    只串行 load 不影响 infer 并发)
  · 模型缓存钉死 checkpoints/(hf_cache / torch_cache / paddlex)
  · 内存回收:gc + CUDA empty_cache + malloc_trim;每次推理后(_RECLAIM_AFTER_INFER
    可关)与卸载时都回收
  · 生命周期日志:每次载入/执行只打两行——开始行(什么+在哪)与带计时的
    收口行,入库入订阅流;**无心跳**,动态计时/进行中态是前端消费方的事
    (锚点时间戳随数据到达,前端本地时钟重渲染即可,不需要服务端周期吐行)
  · 开始/收口配对走结构化 `phase` 字段(logger.py `phase="load:start:<id>"`
    /`"load:finish:<id>"`,infer 同理),消费方按字段精确配对同一次调用——
    不猜测/正则匹配 message 文本,措辞随便怎么改都不影响配对
  · 第三方噪音三件套:线程局部 stdout/stderr 代理、加载期静默 logger、
    transformers 弃用提示过滤

砍(旧世界包袱):
  · import 期一切副作用(logging.basicConfig / logger.setup / 全局 warnings /
    stdout 代理安装)——全部推迟到首次进入引擎时惰性安装
  · rich 单行刷新槽机制(终端原地刷新一行)与周期心跳——生命周期只剩开始/
    收口两行,动态呈现的职责转移给前端(见 phase 字段)
  · span/extra 附加字段(待 task 域迁移需要"进行中卡"时,经类型化表安全加列接回)
"""

from __future__ import annotations

import abc
import contextlib
import gc
import io
import logging
import os
import sys
import threading
import time
import uuid
from contextlib import nullcontext
from enum import Enum
from pathlib import Path
from typing import Any, Generic, Iterator, Optional, Self, TypeVar

from .. import logger

_R = TypeVar("_R")

# 无论线程是否 suppress,始终丢弃包含这些子串的 print(第三方库后台线程的噪音)
_GLOBAL_SUPPRESS_SUBSTRINGS: tuple[str, ...] = (
    "Using cache found in",
)


class _ThreadLocalStdout(io.RawIOBase):
    """线程局部 stdout 代理:各线程独立静默,写入转发原始流。"""

    _local: threading.local = threading.local()

    def __init__(self, real: Any) -> None:
        self._real = real

    def write(self, data: str | bytes) -> int:  # type: ignore[override]
        if isinstance(data, str):
            for pat in _GLOBAL_SUPPRESS_SUBSTRINGS:
                if pat in data:
                    return len(data)
        if getattr(self._local, "suppressed", False):
            return len(data)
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


class _ThreadLocalStderr(_ThreadLocalStdout):
    _local: threading.local = threading.local()


_PROXIES_INSTALLED = False
_INSTALL_LOCK = threading.Lock()
_STDOUT_PROXY: _ThreadLocalStdout | None = None
_STDERR_PROXY: _ThreadLocalStderr | None = None


def _install_output_proxies() -> None:
    """惰性安装 stdout/stderr 线程局部代理(首次进入引擎时;import 零副作用)。"""
    global _PROXIES_INSTALLED, _STDOUT_PROXY, _STDERR_PROXY
    with _INSTALL_LOCK:
        if _PROXIES_INSTALLED:
            return
        _STDOUT_PROXY = _ThreadLocalStdout(sys.stdout)
        _STDERR_PROXY = _ThreadLocalStderr(sys.stderr)
        sys.stdout = _STDOUT_PROXY
        sys.stderr = _STDERR_PROXY
        import warnings
        warnings.filterwarnings("ignore")
        _PROXIES_INSTALLED = True


class _SuppressTransformersNoise(logging.Filter):
    """HF 用 logger.warning_once 提示 tuple past_key_values,不走 warnings 模块。"""

    def filter(self, record: logging.LogRecord) -> bool:  # noqa: A003
        try:
            msg = record.getMessage()
        except Exception:  # noqa: BLE001
            return True
        return not ("past_key_values" in msg and "deprecated" in msg
                    and "Passing a tuple of" in msg)


def models_dir() -> Path:
    """模型权重根目录唯一源:GCP_MODELS_DIR 环境变量(组装点由 config.toml
    [paths].models_dir 导出;.env 亦可设)→ 缺省 CWD 相对 checkpoints/。
    库内任何地方不得再写字面量权重根(=旧 config.toml [models].models_dir)。"""
    return Path(os.environ.get("GCP_MODELS_DIR", "").strip() or "checkpoints")


class DeviceType(Enum):
    CPU = "cpu"
    CUDA = "cuda"
    METAL = "mps"

    def __str__(self) -> str:
        return self.value


# ── 重推理运行时闸(三档约束的第一档:当场拒绝)─────────────────────────────────
# 静态执法(test_import_discipline)拦"代码里写了越界 import";本闸拦"运行时真去载权重":
# 重引擎(HEAVY_INFERENCE=True,由静态测试与"import 推理框架"的自动识别对拍,防漏标)
# 只在管线上下文内允许 __enter__。上下文由 task 管线 runner 经 heavy_inference_scope() 打开。
#
# 语义=**进程级**"有管线在执行"(计数,支持嵌套),不是线程级:管线步内部合法地
# 用线程池并行多卡(实录:S07 按 GPU 起 worker 进 IndexTTS,线程局部标记曾误拒
# 池线程、打死合法任务)。代价如实声明:管线执行期间,其他线程若违规调重引擎,
# 运行时闸不拦(静态执法仍拦其代码);无管线在跑时(违规最常见时刻)照拒。
# 逃生门:GCP_ALLOW_HEAVY_OUTSIDE_PIPELINE=1(手工排障/脚本场景,显式开启)。
_HEAVY_GATE_LOCK = threading.Lock()
_heavy_gate_depth = 0


@contextlib.contextmanager
def heavy_inference_scope():
    """管线执行上下文:仅 task 管线 runner 进入。进程级计数,嵌套安全。"""
    global _heavy_gate_depth
    with _HEAVY_GATE_LOCK:
        _heavy_gate_depth += 1
    try:
        yield
    finally:
        with _HEAVY_GATE_LOCK:
            _heavy_gate_depth -= 1


def _heavy_gate_open() -> bool:
    return _heavy_gate_depth > 0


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


class BaseModel(Generic[_R], abc.ABC):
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

    # 重推理引擎子类置 True(载权重上 GPU):__enter__ 只在管线上下文内放行。
    # 标记须与静态识别(import 推理框架)一致——test_import_discipline 对拍执法。
    HEAVY_INFERENCE: bool = False

    _LOAD_LOCKS_GUARD = threading.Lock()
    _CLASS_LOAD_LOCKS: dict[type, threading.RLock] = {}
    _DEVICE_LOAD_LOCKS: dict[str, threading.RLock] = {}

    _LOAD_QUIET_LOGGERS: tuple[str, ...] = (
        "whisperx", "faster_whisper", "whisper", "pyannote", "speechbrain",
        "transformers", "diffusers", "huggingface_hub", "silero", "torch",
        "demucs", "accelerate",
    )

    def __init__(self) -> None:
        self.model: Any = None
        self.device: str = "auto"
        self.model_name: str | None = None
        self._model_source: str | None = None
        self._model_cache_path: str | None = None
        self._is_loaded = False
        self._infer_progress_hint: str = ""

    # ── 环境与资源 ───────────────────────────────────────────────────────────

    @staticmethod
    def _ensure_model_cache_env() -> None:
        """模型下载缓存统一进权重根目录,避免权重散落用户目录(与原版一致)。"""
        hf = models_dir() / "hf_cache"
        hf.mkdir(parents=True, exist_ok=True)
        for var in ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE",
                    "TRANSFORMERS_CACHE"):
            os.environ.setdefault(var, str(hf.resolve()))
        torch_cache = models_dir() / "torch_cache"
        torch_cache.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("TORCH_HOME", str(torch_cache.resolve()))
        paddlex = models_dir() / "paddlex"
        paddlex.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(paddlex.resolve()))

    @staticmethod
    def _reclaim_memory() -> None:
        """gc + CUDA 缓存 + malloc_trim,统一还给驱动/内核(与原版一致)。"""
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

    @staticmethod
    def _get_best_device(device_id: Optional[int] = None) -> str:
        """设备自选:-1=cpu;指定 id 校验;auto=真实空闲显存最大的卡(nvidia-smi
        优先,torch 回退);无 torch/无卡=cpu。逻辑与原版逐行同构。"""
        try:
            import torch

            if device_id == -1:
                return "cpu"
            if device_id is not None and device_id >= 0:
                if not torch.cuda.is_available():
                    raise ValueError(
                        f"GPU requested (device_id={device_id}) but no CUDA device available")
                if device_id >= torch.cuda.device_count():
                    raise ValueError(
                        f"Invalid device_id={device_id}. "
                        f"Available GPUs: {torch.cuda.device_count()}")
                return f"cuda:{device_id}"

            if torch.cuda.is_available():
                best, best_mem = 0, 0
                try:
                    import subprocess
                    r = subprocess.run(
                        ["nvidia-smi", "--query-gpu=memory.free",
                         "--format=csv,noheader,nounits"],
                        capture_output=True, text=True, timeout=5)
                    if r.returncode == 0:
                        for i, mb in enumerate(
                                int(x.strip()) for x in r.stdout.strip().split("\n")):
                            if mb > best_mem:
                                best_mem, best = mb, i
                        return f"cuda:{best}"
                except Exception:  # noqa: BLE001
                    pass
                for i in range(torch.cuda.device_count()):
                    mem = torch.cuda.mem_get_info(i)[0]
                    if mem > best_mem:
                        best_mem, best = mem, i
                return f"cuda:{best}"
            return "cpu"
        except ImportError:
            return "cpu"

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
        op_id = uuid.uuid4().hex[:8]   # 与收口行精确配对(结构化 phase,不猜文本)
        logger.info("载入开始%s → 设备=%s",
                    f":{desc}" if desc else "", device_label,
                    layer="ENGINES", component=eng, phase=f"load:start:{op_id}")
        t0 = time.perf_counter()
        ok = False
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
            for h in targets:
                with contextlib.suppress(Exception):
                    h.removeFilter(tf_filter)
            elapsed = time.perf_counter() - t0
            logger.info("%s,耗时 %.2f 秒 device=%s source=%s cache=%s",
                        "载入完成" if ok else "载入失败", elapsed, device_label,
                        self._model_source or "unset",
                        self._model_cache_path or "unset",
                        layer="ENGINES", component=eng, phase=f"load:finish:{op_id}")

    @abc.abstractmethod
    def _load_impl(self, device_id: Optional[str] = None) -> None:
        """子类实现实际加载。必须赋值 self.model 并置推理模式。"""

    def __enter__(self) -> Self:
        if not self._is_loaded:
            if (self.HEAVY_INFERENCE and not _heavy_gate_open()
                    and os.environ.get("GCP_ALLOW_HEAVY_OUTSIDE_PIPELINE") != "1"):
                raise RuntimeError(
                    f"{type(self).__name__} 是重推理引擎(载权重上 GPU),只准在 task 管线"
                    "上下文内使用(heavy_inference_scope)——域服务/handler 直调会与运行中"
                    "的任务抢显卡。手工排障可显式设 GCP_ALLOW_HEAVY_OUTSIDE_PIPELINE=1 放行")
            try:
                _install_output_proxies()
                BaseModel._ensure_model_cache_env()
                device = (self._get_best_device()
                          if self.device in (None, "", "auto") else self.device)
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
        """幂等释放(与原版一致):清资源 → 归零状态 → 统一回收内存。"""
        if self._is_loaded:
            self._release_resources()
            self._is_loaded = False
            self.model = None
            self._reclaim_memory()

    def _release_resources(self) -> None:
        """子类重写:del self.model / empty_cache 等。基类管状态标记。"""

    def _get_inference_context(self):
        """PyTorch 子类可重写为 torch.no_grad();默认 nullcontext。"""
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
                parts.append(f"dict({', '.join(list(a)[:4])})")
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
                parts.append(f"{k}{{{', '.join(list(v)[:4])}}}")
            else:
                parts.append(f"{k}=<{type(v).__name__}>")
        return " ".join(parts)

    def infer(self, *args: Any, suppress_logs: bool = True, **kwargs: Any) -> _R:
        """统一推理入口:开始行(执行什么+在哪)+ 带计时/摘要的收口行,两条,
        无心跳;推理后按 _RECLAIM_AFTER_INFER 回收缓存。"""
        if not self._is_loaded:
            raise RuntimeError("Model is not loaded. Use 'with' statement.")
        eng = self.__class__.__name__
        desc = self._describe_infer(args, kwargs)
        op_id = uuid.uuid4().hex[:8]   # 与收口行精确配对(结构化 phase,不猜文本)
        logger.info("执行开始%s @ %s",
                    f":{desc}" if desc else "", self.device or "cpu",
                    layer="ENGINES", component=eng, phase=f"infer:start:{op_id}")
        t0 = time.perf_counter()
        summary = "result=<none>"
        try:
            if suppress_logs and _PROXIES_INSTALLED:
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
            return result
        finally:
            self._infer_progress_hint = ""
            elapsed = time.perf_counter() - t0
            logger.info("执行完成,耗时 %.2f 秒 %s", elapsed, summary,
                        layer="ENGINES", component=eng, phase=f"infer:finish:{op_id}")
            if self._RECLAIM_AFTER_INFER:
                with contextlib.suppress(Exception):
                    self._reclaim_memory()

    @abc.abstractmethod
    def _infer_impl(self, *args: Any, **kwargs: Any) -> _R:
        """具体推理逻辑。【强制】无状态:禁改 self,仅局部变量。"""
