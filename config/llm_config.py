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


def ollama_host() -> str:
    """ollama 端点唯一取值链:engines_settings(prime 进 _ENGINE_CFG)→ OLLAMA_HOST 环境(.env)
    → 本机 11434。**统一**:所有 LLM 引擎经 __init__ 走这里,库内不得再写字面量端点。"""
    return (str(_ENGINE_CFG.get("ollama_host") or "").strip().rstrip("/")
            or os.environ.get("OLLAMA_HOST", "").strip().rstrip("/")
            or "http://localhost:11434")

