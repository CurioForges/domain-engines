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
  · 开始/收口配对走结构化 `phase` 字段（`call|load|infer|tool|download|stage:<start|finish|fail|cancel>:<call_id>`；引擎内部其它日志统一为 `scope:<kind>:<call_id>`）
    /`"load:finish:<id>"`,infer 同理),消费方按字段精确配对同一次调用——
    不猜测/正则匹配 message 文本,措辞随便怎么改都不影响配对
  · 第三方噪音三件套:线程局部 stdout/stderr 代理、加载期静默 logger、
    transformers 弃用提示过滤

砍(旧世界包袱):
  · import 期一切副作用(logging.basicConfig / logger.setup / 全局 warnings /
    stdout 代理安装)——全部推迟到首次进入引擎时惰性安装
  · rich 单行刷新槽机制(终端原地刷新一行)与周期心跳——生命周期只剩开始/
    收口两行,动态呈现的职责转移给前端(见 phase 字段)
  · span/extra 附加字段(如需"进行中卡",经类型化表安全加列接回)

包结构(2026-10 由单文件 base.py 拆出,依赖单向,行为不变):
  quiet / gates / device / envs / ipc   —— 叶子工具(互不依赖)
  weights            → device
  subprocess_infer   → envs, gates, ipc          (_SubprocessInferMixin)
  concurrent         → device, envs, gates, ipc  (_ConcurrentMixin)
  model              → 以上全部                    (BaseModel = 两个 mixin + 核心生命周期)
本 __init__ 再导出拆分前 ``base`` 模块的全部名字,``from ..base import X`` 零改动;运行时会改写的
模块级状态(_PROXIES_INSTALLED 等)经 __getattr__ 实时转发,读到的永远是当前值。
"""

from __future__ import annotations

from .device import (  # noqa: F401
    DeviceType,
    _gpu_free_mb,
)
from .envs import (  # noqa: F401
    _ENV_BUILD_LOCK,
    _SPAWN_EXEC_LOCK,
    _rebind_site_packages,
    _resolve_env,
    env_paths,
)
from .gates import (  # noqa: F401
    _CANCEL_CTX,
    _HEAVY_GATE_LOCK,
    _current_cancel,
    _heavy_gate_open,
    cancellation_scope,
    heavy_inference_scope,
)
from .ipc import (  # noqa: F401
    _MpQueueLogHandler,
)
from .quiet import (  # noqa: F401
    _GLOBAL_SUPPRESS_SUBSTRINGS,
    _INSTALL_LOCK,
    _SuppressTransformersNoise,
    _ThreadLocalStderr,
    _ThreadLocalStdout,
    _install_output_proxies,
)
from .weights import (  # noqa: F401
    _T,
    MODELS_MIRROR,
    fetch_gdrive,
    fetch_hf,
    fetch_http_segmented,
    fetch_model,
    fetch_ngc,
    hf_offline,
    load_local_first,
    models_dir,
)
from .subprocess_infer import (  # noqa: F401
    _mp_rpc_worker,
)
from .concurrent import (  # noqa: F401
    _mp_default_work,
    _mp_worker,
)
from .model import (  # noqa: F401
    BaseModel,
    _R,
    _summarize_infer_result,
)

_DYNAMIC = {"_PROXIES_INSTALLED": "quiet", "_STDOUT_PROXY": "quiet", "_STDERR_PROXY": "quiet",
            "_heavy_gate_depth": "gates"}


def __getattr__(name: str):
    """运行时会改写的模块级状态:转发到所属子模块的当前值(静态再导出会冻结成导入瞬间的副本)。"""
    mod = _DYNAMIC.get(name)
    if mod is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib
    return getattr(importlib.import_module(f"{__name__}.{mod}"), name)
