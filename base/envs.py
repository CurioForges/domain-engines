"""专属依赖环境(引擎 ENV):<变体根>/.venvs/<env>/ 解析与自建、跨环境 spawn 的解释器切换锁与 site-packages 换绑。"""

from __future__ import annotations

import threading
from pathlib import Path

from atelier_core.core import logger

# set_executable 是 spawn 模块的全局状态(非 per-context),跨环境 spawn 须在此锁内设置+还原
_SPAWN_EXEC_LOCK = threading.Lock()


_ENV_BUILD_LOCK = threading.Lock()


def _resolve_env(env: str) -> tuple[str, str] | None:
    """环境名 → (解释器, site-packages);未就绪返回 None。约定位置 ``<变体根>/.venvs/<env>/``。"""
    base = Path(__file__).resolve().parents[3] / ".venvs" / env   # base/envs.py → 变体根
    py = base / "bin" / "python"
    sp = list(base.glob("lib/python*/site-packages"))
    return (str(py), str(sp[0])) if py.exists() and sp else None


def env_paths(env: str) -> tuple[str, str]:
    """环境名 → (解释器路径, site-packages 路径);**不存在则当场按清单自建**。

    自建而非报错的理由:环境缺失多半是部署漏跑一步,而这个缺失要到任务跑进该引擎时才暴露
    (此时可能已耗掉十几分钟的转码/配音)。就地建好比中断整条任务划算。

    建的过程**逐行实时进日志**(冷缓存下要下数 GB、耗时数分钟),否则看起来像卡死。
    建完仍解析不到就显式抛错 —— 不静默回落主环境(那会让引擎在错误的依赖上跑出诡异结果)。
    """
    got = _resolve_env(env)
    if got:
        return got
    with _ENV_BUILD_LOCK:
        got = _resolve_env(env)          # 拿到锁后重查:可能已被前一个等锁者建好
        if got:
            return got
        logger.info("专属依赖环境 %s 未就绪,开始自建(冷缓存下需数分钟)", env,
                    layer="ENGINES", component="EnvBuild")
        from ..build_envs import build as _build_env
        _build_env(env, emit=lambda line: logger.info("  uv | %s", line,
                                                      layer="ENGINES", component="EnvBuild"))
    got = _resolve_env(env)
    if not got:
        raise RuntimeError(
            f"专属依赖环境 {env!r} 自建后仍不可用(期望 <变体根>/.venvs/{env}/)。"
            f"该引擎的依赖与主环境不可共存,不能回落主环境跑 —— 请检查 "
            f"src/engines/requirements-{env}.txt 与 uv 的可用性。")
    return got


def _rebind_site_packages(site_dir: str) -> None:
    """把子进程继承来的**父环境** site-packages 换成本环境的 —— 跨环境 spawn 的关键一步。

    spawn 协议会把父进程的 ``sys.path`` 打包进 preparation_data、在子进程启动时覆盖掉子进程
    自己算出的路径。于是**光换解释器二进制没用**:实测 set_executable 指到另一个 venv 后,
    解释器确实换了,但 diffusers 仍从父环境解析(0.39 而非子环境的 0.41.dev)。必须在 worker
    入口显式掰回来。

    只动 site-packages:仓库源码路径(src/…)两边共用同一份,必须保留。
    """
    import sys as _s
    _s.path = [q for q in _s.path if "site-packages" not in q]
    _s.path.insert(0, site_dir)
