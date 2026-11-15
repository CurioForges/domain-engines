"""引擎域的日志出口：stdlib logging ⟷ 内核 ``sdk.logger``。

引擎域内部（含子进程）一律用 stdlib logging 记录；这里在**域边界**把记录规范成内核
LogRecord 能接受的字段，再交给 ``sdk.logger``。规范化是强制的：级别名、时间戳、文本字段
的类型与长度、``frac`` 范围都在这里收口，因此从子进程队列回灌的记录也一定是合法记录。
"""
from __future__ import annotations

import contextvars
import logging
import math
import re
import threading
import time
from typing import Any

_LEVEL_METHOD = {
    "DEBUG": "debug",
    "INFO": "info",
    "WARNING": "warn",
    "WARN": "warn",
    "ERROR": "error",
    "CRITICAL": "error",
    "FATAL": "error",
}
_TEXT_LIMIT = 4096
_MESSAGE_LIMIT = 16000
_phase_var: contextvars.ContextVar[str] = contextvars.ContextVar("atelier_engine_phase", default="")
_PHASE_RE = re.compile(r'^(?:(?P<scope>scope):)?(?P<kind>[A-Za-z_]+):(?P<status>start|finish|fail|cancel|interrupted)(?::(?P<id>.*))?$')
_SCOPE_RE = re.compile(r'^scope:(?P<kind>[A-Za-z_]+)(?::(?P<id>.*))?$')


def canonical_phase(phase: str, call_id: str | None) -> str:
    """把引擎内部写的 phase 统一成主进程的 call_id 版本。

    引擎只应写 ``kind:status``（如 ``load:start``）；即使写了别的 id（历史/第三方），
    也在这里替换成当前调用 id，避免日志落到另一张卡或变成无主日志。
    """
    text = str(phase or '').strip()
    if not text or not call_id:
        return text
    match = _PHASE_RE.match(text)
    if match:
        prefix = 'scope:' if match.group('scope') else ''
        return f"{prefix}{match.group('kind')}:{match.group('status')}:{call_id}"
    match = _SCOPE_RE.match(text)
    if match:
        return f"scope:{match.group('kind')}:{call_id}"
    return text
_LOCAL_SINK: Callable[[dict], None] | None = None


def set_local_sink(sink: Callable[[dict], None] | None) -> None:
    """worker 进程内：记录没有 SDK 时交给这个 sink（通常是 stdout/IPC 日志队列）。"""
    global _LOCAL_SINK
    _LOCAL_SINK = sink


class phase_scope:
    """在作用域内给所有记录附加 ``phase`` 字段（替代 0.2 的 push_scope/pop_scope）。

    输出 ``scope:<kind>:<op_id>``：内部日志因此能挂到同一次调用卡上，而不是被前端
    当成没有调用 id 的独立“运行日志”。既支持 ``with phase_scope("load", op_id):``，
    也支持手工 ``enter()/exit()``，以便留在原有的 try/finally 结构里。
    """

    def __init__(self, kind: str, op_id: str = "") -> None:
        value = f"scope:{kind}:{op_id}" if op_id else f"scope:{kind}"
        self._value = value[:128]
        self._token: contextvars.Token | None = None

    def enter(self) -> "phase_scope":
        self._token = _phase_var.set(self._value)
        return self

    def exit(self) -> None:
        if self._token is not None:
            _phase_var.reset(self._token)
            self._token = None

    def __enter__(self) -> "phase_scope":
        return self.enter()

    def __exit__(self, *exc: Any) -> None:
        self.exit()


def _text(value: Any, limit: int = _TEXT_LIMIT) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        try:
            value = str(value)
        except Exception:  # noqa: BLE001 - 任意对象的 __str__ 都可能失败
            return ""
    return value.strip()[:limit]


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def level_method(payload: dict) -> str:
    """标准级别名 → sdk.logger 方法；自定义级别按数值区间归并。"""
    raw = _text(payload.get("level"), 32).upper()
    method = _LEVEL_METHOD.get(raw)
    if method is not None:
        return method
    levelno = _number(payload.get("levelno"))
    if levelno is None:
        return "info"
    if levelno >= 40:
        return "error"
    if levelno >= 30:
        return "warn"
    if levelno >= 20:
        return "info"
    return "debug"


def normalize(payload: Any) -> tuple[str, str, dict]:
    """任意来源的记录 → (logger 方法, 消息, 只含内核认识字段的 kwargs)。"""
    if not isinstance(payload, dict):
        payload = {"message": "" if payload is None else payload}

    method = level_method(payload)
    message = _text(payload.get("message"), _MESSAGE_LIMIT)
    fields: dict[str, Any] = {}

    layer = _text(payload.get("layer"), 64)
    if layer:
        fields["layer"] = layer
    component = _text(payload.get("component"), 64)
    if component:
        fields["component"] = component
    phase = _text(payload.get("phase"), 128)
    if phase:
        fields["phase"] = phase

    ts = _number(payload.get("ts"))
    if ts is not None and ts > 0:
        fields["ts"] = ts

    if payload.get("console_only") is True:
        fields["console_only"] = True

    if payload.get("ephemeral") is True:
        fields["ephemeral"] = True
        key = _text(payload.get("key"), 128)
        if key:
            fields["key"] = key
        frac = _number(payload.get("frac"))
        if frac is not None:
            fields["frac"] = max(0.0, min(1.0, frac))
        if payload.get("waiting") is True:
            fields["waiting"] = True
        if payload.get("done") is True:
            fields["done"] = True
        state = _text(payload.get("state"), 32)
        if state:
            fields["state"] = state

    if not message and not fields.get("ephemeral"):
        message = "(空日志)"
    return method, message, fields


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
# 通用 tqdm 字节进度条。常见写法（前缀可省）：
#   Downloading [gpt.pth]:  39%|###9      | 227M/579M [02:25<00:33, 11.1MB/s]   ← modelscope
#   model.safetensors: 33%|###3| 380M/1.11G [01:15<01:02, 12.7MB/s]            ← huggingface_hub
#   100%|##########| 4.17k/4.17k [00:00<00:00, 10.6kB/s]                      ← 无前缀 + 小写单位
# 只认"NN%|bar| 已传/总量 [已用<剩余, 速率]"这种结构，普通日志不会被误伤。
_PROGRESS_RE = re.compile(
    r"(?:(?P<label>[^:\r\n]{1,120}?):\s*)?"
    r"(?P<pct>\d{1,3})%\|[^|]*\|\s*"
    r"(?P<done>[0-9.]+[kKmMgGtTpP]?[bB]?)/(?P<total>[0-9.]+[kKmMgGtTpP]?[bB]?)"
    r"\s*\[(?P<eta>[^,\]]*)(?:,\s*(?P<rate>[^\]]+))?\]"
)
_PROGRESS_LOCK = threading.Lock()
_PROGRESS_SEEN: dict[str, tuple[float, int]] = {}
_PROGRESS_INTERVAL = 1.0   # 同一文件最快 1 秒一条
_PROGRESS_STEP = 1         # 或者进度涨 1%


def collapse_progress(payload: dict) -> dict | None:
    """把下载进度条折成**一条**可原地刷新的 ephemeral 记录。

    modelscope 的 ``tqdm(desc='Downloading [文件]')`` 每重绘一次就经日志桥进一条记录
    (实测 17–20 条/秒,一次 3G 权重就是几万条),把运行日志和历史一起冲掉。
    这里把它压成 ``key='download:<文件>'`` 的 ephemeral 行:前端只有一行原地刷新,
    落库也只留最后一次。返回 None 表示这次重绘不值得发(1 秒内且进度没涨 1%)。

    只认通用的 tqdm 字节进度条结构（``NN%|bar| 已传/总量 [已用<剩余, 速率]``）；
    其它日志原样返回，不改变语义。一行里若拼了多帧，取**最后一个**（最新进度）。
    """
    if not isinstance(payload, dict):
        return payload
    message = str(payload.get("message") or "")
    if "%|" not in message:
        return payload
    text = _ANSI_RE.sub("", message).replace("\r", " ")
    matches = list(_PROGRESS_RE.finditer(text))
    if not matches:
        return payload
    match = matches[-1]

    label = (match.group("label") or "").strip()
    if label.startswith("Downloading ["):
        name = label[len("Downloading ["):].rstrip("]").strip()
    else:
        name = label or "模型权重"
    pct = max(0, min(100, int(match.group("pct"))))
    key = f"download:{name}"
    now = time.time()
    with _PROGRESS_LOCK:
        last = _PROGRESS_SEEN.get(key)
        if last and pct < 100 and (now - last[0]) < _PROGRESS_INTERVAL and (pct - last[1]) < _PROGRESS_STEP:
            return None
        if pct >= 100:
            _PROGRESS_SEEN.pop(key, None)
        else:
            _PROGRESS_SEEN[key] = (now, pct)

    detail = [f"{pct}%", f"{match.group('done')}/{match.group('total')}"]
    rate = (match.group("rate") or "").strip()
    if rate:
        detail.append(rate)
    collapsed = dict(payload)
    collapsed.update(
        message=f"下载 {name} " + ", ".join(detail),
        level="INFO",          # 进度不是告警:折过来的行统一按进度记录走
        component="Download",
        ephemeral=True,
        key=key,
        frac=pct / 100.0,
        # waiting 的语义是"排队等资源"：前端见到它就显示「等待资源」且不看 frac。
        # 下载是在跑不是等资源，必须留 false，进度条才按 frac 画、徽标显示「执行中」。
        waiting=False,
        done=pct >= 100,
    )
    return collapsed


def emit(sdk: Any, payload: Any) -> None:
    """把一条记录交给内核；任何异常都不允许影响调用方（日志不能反噬业务）。

    worker 进程里没有 ``sdk``：回退到 ``_LOCAL_SINK``，由 worker 的日志出口统一转发。
    """
    try:
        if sdk is None:
            method, message, fields = normalize(payload)
            if _LOCAL_SINK is not None:
                _LOCAL_SINK({'level': method, 'message': message, **fields})
            return
        method, message, fields = normalize(payload)
        getattr(sdk.logger, method)(message, **fields)
    except Exception:  # noqa: BLE001
        pass


class KernelLogHandler(logging.Handler):
    """主进程用的桥：把本进程的 stdlib 记录转成内核日志。"""

    def __init__(self, sdk: Any) -> None:
        super().__init__(level=logging.NOTSET)
        self._sdk = sdk

    def emit(self, record: logging.LogRecord) -> None:
        try:
            payload = collapse_progress(record_to_payload(record))
            if payload is None:      # 进度条重绘被节流掉:这条不值得记录
                return
            emit(self._sdk, payload)
        except Exception:  # noqa: BLE001 - 日志失败只走 logging 自身的错误处理
            self.handleError(record)


def record_to_payload(record: logging.LogRecord, *, identity: str = "") -> dict:
    """stdlib 记录 → 可序列化、字段受限的载荷（子进程转发与主进程桥共用）。"""
    phase = getattr(record, "phase", "") or _phase_var.get()
    if not phase:
        try:
            from ..execution.call_context import current as _current_call
            call_id = _current_call()
        except Exception:  # noqa: BLE001 - 取不到调用上下文就保持无 phase
            call_id = None
        if call_id:
            phase = f"scope:detail:{call_id}"
    payload: dict[str, Any] = {
        "ts": float(record.created),
        "level": record.levelname,
        "levelno": record.levelno,
        "message": record.getMessage(),
        "layer": getattr(record, "layer", "") or "ENGINES",
        "component": getattr(record, "component", "") or identity,
        "phase": phase,
    }
    if getattr(record, "console_only", False):
        payload["console_only"] = True
    if getattr(record, "ephemeral", False):
        payload["ephemeral"] = True
        for key in ("key", "frac", "waiting", "done", "state"):
            if hasattr(record, key):
                value = getattr(record, key)
                if isinstance(value, (str, int, float, bool)) and value is not None:
                    payload[key] = value
    return payload


def install(sdk: Any, *, level: int = logging.INFO) -> logging.Logger:
    """主进程：接管 root logger（去掉控制台 handler，避免与内核终端输出重复）。"""
    root = logging.getLogger()
    for handler in list(root.handlers):
        if isinstance(handler, (KernelLogHandler, logging.StreamHandler)):
            root.removeHandler(handler)
    root.addHandler(KernelLogHandler(sdk))
    if root.level == logging.NOTSET or root.level > level:
        root.setLevel(level)
    return root
