"""输出静默:线程局部 stdout/stderr 代理(首次进入引擎时惰性安装,import 零副作用)+ transformers 噪音过滤。

``_PROXIES_INSTALLED`` 等是运行时会改写的模块级标志——别处须按 ``quiet._PROXIES_INSTALLED`` 读模块属性,
不可 ``from .quiet import _PROXIES_INSTALLED``(那是导入瞬间的副本,之后永远是 False)。"""

from __future__ import annotations

import io
import logging
import sys
import threading
from typing import Any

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
