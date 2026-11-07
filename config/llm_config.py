"""Pure LLM configuration; safe to import in the lightweight controller."""
import os

_ENGINE_CFG: dict = {}


def prime_engine_config(settings: dict) -> None:
    """把 engines_settings 快照灌进引擎侧模块级配置(见 _ENGINE_CFG)。runner 在 task 进程按 job
    peek 后调用 → 该进程内后续所有 LLM 引擎构造自读到前端设置(改设置下一轮 job 生效)。"""
    _ENGINE_CFG.clear()
    if settings:
        _ENGINE_CFG.update({k: v for k, v in settings.items() if v not in (None, "")})


def configured_model(key: str, fallback: str) -> str:
    """取 engines_settings 里某模型名(prime 进 _ENGINE_CFG),空则用 fallback(引擎类默认)。
    供非 LLMBaseEngine 的引擎(如 CoverEngine 视觉校验)也自读设置,单一取值口。"""
    return str(_ENGINE_CFG.get(key) or fallback)


def _client_host(value) -> str:
    """把设置/环境里的地址规范成客户端可用的 URL。

    - 允许只写 host[:port]（设置页就是这样填的），补齐 http://；
    - OLLAMA_HOST 常被服务端设成 0.0.0.0（监听地址），客户端连它没有意义，换成 127.0.0.1；
    - 回环地址未写端口时补 11434。
    """
    from urllib.parse import urlsplit, urlunsplit

    host = str(value or "").strip().rstrip("/")
    if not host:
        return ""
    if "://" not in host:
        host = "http://" + host
    parsed = urlsplit(host)
    name = (parsed.hostname or "").lower()
    if name in ("0.0.0.0", "::", "[::]"):
        name = "127.0.0.1"
    port = parsed.port
    if port is None and name in ("127.0.0.1", "localhost", "::1"):
        port = 11434
    netloc = name if port is None else f"{name}:{port}"
    return urlunsplit((parsed.scheme, netloc, parsed.path, "", ""))


def ollama_host() -> str:
    """ollama 端点唯一取值链:engines_settings(prime 进 _ENGINE_CFG)→ OLLAMA_HOST 环境(.env)
    → 本机 11434。**统一**:所有 LLM 引擎经 __init__ 走这里,库内不得再写字面量端点。"""
    return (_client_host(_ENGINE_CFG.get("ollama_host"))
            or _client_host(os.environ.get("OLLAMA_HOST", ""))
            or "http://localhost:11434")

