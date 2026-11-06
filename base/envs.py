"""执行环境按需构建与路径解析；同环境进程池兼容构件。"""

from __future__ import annotations

import logging
import threading
from pathlib import Path

logger = logging.getLogger(__name__)

# set_executable 是 spawn 模块的全局状态(非 per-context),跨环境 spawn 须在此锁内设置+还原
_SPAWN_EXEC_LOCK = threading.Lock()


_ENV_BUILD_LOCK = threading.Lock()


def _resolve_env(env: str) -> tuple[str, str] | None:
    from domains.engines.environments.profiles import ensure_python
    py = ensure_python(env, emit=lambda message: logger.info(message, extra={'component': 'Environment'}))
    windows_sites = py.parent.parent / 'Lib/site-packages'
    if windows_sites.is_dir():
        return str(py), str(windows_sites)
    sites = list(py.parent.parent.glob('lib/python*/site-packages'))
    return (str(py), str(sites[0])) if sites else None


def env_paths(env: str) -> tuple[str, str]:
    got = _resolve_env(env)
    if got is None:
        raise RuntimeError(f'引擎环境 {env!r} 未就绪；须先构建，不能回落主环境')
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
