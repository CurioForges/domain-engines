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
import collections
import contextlib
import contextvars
import gc
import io
import logging
import os
import sys
import threading
import time
import uuid
from contextlib import AbstractContextManager, nullcontext
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Generic, Iterator, Optional, Self, Sequence, TypeVar

from atelier_core.core import logger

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


# set_executable 是 spawn 模块的全局状态(非 per-context),跨环境 spawn 须在此锁内设置+还原
_SPAWN_EXEC_LOCK = threading.Lock()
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


def fetch_gdrive(file_id: str, dest: Path, *, desc: str = "") -> None:
    """引擎自管权重下载 —— 从 Google Drive 拉大文件到 dest(gdown 处理大文件确认页;
    原子:先写 .part 再 rename,避免半截文件被当成已就绪)。缺权重的引擎自己调。"""
    import gdown
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    logger.info("自动下载权重(GDrive)%s → %s", desc or file_id, dest,
                layer="ENGINES", component="ModelFetch")
    gdown.download(id=file_id, output=str(tmp), quiet=False)
    if not tmp.exists() or tmp.stat().st_size == 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"GDrive 权重下载失败: {desc or file_id}")
    tmp.rename(dest)
    logger.info("权重下载完成 → %s", dest, layer="ENGINES", component="ModelFetch")


def fetch_hf(repo_id: str, filename: str, dest_dir: Path, *, desc: str = "") -> Path:
    """引擎自管权重下载 —— 从 HuggingFace 拉单文件到 dest_dir,返回落地路径。
    gated 仓(如 pyannote/FLUX)需环境有 HUGGINGFACE_TOKEN 且已在 HF 接受许可。"""
    from huggingface_hub import hf_hub_download
    Path(dest_dir).mkdir(parents=True, exist_ok=True)
    logger.info("自动下载权重(HF)%s %s/%s", desc, repo_id, filename,
                layer="ENGINES", component="ModelFetch")
    return Path(hf_hub_download(repo_id=repo_id, filename=filename, local_dir=str(dest_dir)))


def fetch_http_segmented(url: str, dest: Path, sha256: str, *, size: Optional[int] = None,
                         connections: int = 8, desc: str = "") -> Path:
    """引擎自管权重下载 —— 大文件多连接分段下载 + sha256 校验(单连接慢、服务器支持 Range 时用,如 ModelScope 镜像)。

    预分配 ``<dest>.part``,N 个线程各取一段按偏移写入;每段进度记在 ``<dest>.part.json``,中断后重调只补缺;
    全部下完校验 sha256,**通过才改名为正式文件名**,不通过显式失败(保留 .part 供排查)——不留"看似就绪"的半截文件。
    已存在的正式文件直接返回(调用方负责是否复验)。
    """
    import hashlib
    import json
    import requests

    dest = Path(dest)
    if dest.is_file():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    head = requests.get(url, headers={"Range": "bytes=0-0"}, timeout=60, stream=True)
    head.close()
    cr = head.headers.get("Content-Range", "")
    if head.status_code != 206 or "/" not in cr:
        raise RuntimeError(f"服务器不支持分段下载({head.status_code} {cr!r}):{url}")
    total = int(cr.rsplit("/", 1)[1])
    if size is not None and total != size:
        raise RuntimeError(f"远端大小 {total} 与期望 {size} 不符:{url}")
    part, state_f = Path(str(dest) + ".part"), Path(str(dest) + ".part.json")
    seg = -(-total // connections)
    state = (json.loads(state_f.read_text()) if state_f.is_file()
             else {"total": total, "segs": [[i * seg, min((i + 1) * seg, total), i * seg] for i in range(connections)]})
    if state["total"] != total:
        raise RuntimeError(f"远端大小变了({state['total']} → {total}),删掉 {part} 与 {state_f} 后重下")
    logger.info("自动下载权重(分段 ×%d)%s %.1fG → %s", len(state["segs"]), desc or url, total / 1e9, dest,
                layer="ENGINES", component="ModelFetch")
    fd = os.open(part, os.O_RDWR | os.O_CREAT)
    os.ftruncate(fd, total)
    lock = threading.Lock()
    errors: list[str] = []

    def work(i: int) -> None:
        _, end, pos = state["segs"][i]
        for attempt in range(1, 21):
            if pos >= end:
                return
            try:
                with requests.get(url, headers={"Range": f"bytes={pos}-{end - 1}"}, stream=True, timeout=60) as r:
                    if r.status_code != 206:
                        raise RuntimeError(f"HTTP {r.status_code}")
                    for b in r.iter_content(8 << 20):
                        os.pwrite(fd, b, pos)
                        pos += len(b)
                        with lock:
                            state["segs"][i][2] = pos
                return
            except Exception as e:  # noqa: BLE001 —— 网络抖动:从断点重连,20 次仍败才算失败
                logger.warning("分段 %d 第 %d 次中断:%s", i, attempt, str(e)[:120],
                               layer="ENGINES", component="ModelFetch")
                time.sleep(5)
        errors.append(f"分段 {i} 重试 20 次仍失败")

    threads = [threading.Thread(target=work, args=(i,), daemon=True) for i in range(len(state["segs"]))]
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        time.sleep(15)
        with lock:
            state_f.write_text(json.dumps(state))
    os.close(fd)
    state_f.write_text(json.dumps(state))
    if errors:
        raise RuntimeError(f"下载失败 {desc or url}:{'; '.join(errors)}")
    h = hashlib.sha256()
    with part.open("rb") as f:
        for b in iter(lambda: f.read(64 << 20), b""):
            h.update(b)
    if h.hexdigest() != sha256:
        raise RuntimeError(f"sha256 不符 {desc or url}:{h.hexdigest()} ≠ {sha256}(保留 {part} 供排查)")
    part.rename(dest)
    state_f.unlink()
    logger.info("权重下载并校验通过 → %s", dest, layer="ENGINES", component="ModelFetch")
    return dest


@contextlib.contextmanager
def hf_offline() -> Iterator[None]:
    """运行期**真**关闭 HuggingFace 联网(库已 import 之后也生效),退出时强制写回原值。

    **必须改模块属性,设环境变量无效**:hub 在 import 时把 ``HF_HUB_OFFLINE`` 求值成模块常量
    (``huggingface_hub/constants.py``),transformers 又在 ``utils/hub.py`` 快照一次;库一旦
    import,再改 env 什么都不变(实测)。覆盖面 = 源码确认的全部读取点:
      · ``huggingface_hub.constants.HF_HUB_OFFLINE``——建 session 时读,故须 ``reset_sessions``
      · ``transformers.utils.hub._is_offline_mode``——transformers 各处 ``is_offline_mode()`` 读它
      · diffusers ``utils.hub_utils`` / ``loaders.lora_base`` 的 from-import 副本
      · env ``HF_HUB_OFFLINE``/``TRANSFORMERS_OFFLINE``——peft 调用期读 env;及上下文内首次 import 的库
    退出时**无条件**把模块属性写回"进入前 env 的语义值":防某库在上下文内才首次 import、常量被
    永久算成 True,致之后的兜底下载连不上网。

    进程级全局改动:重引擎在独立子进程内载入(SUBPROCESS_INFER)天然隔离;载入本身也经类锁/设备锁串行。
    """
    import importlib

    env_keys = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    env_prev = {k: os.environ.get(k) for k in env_keys}
    orig = any(str(v or "").upper() in {"1", "ON", "YES", "TRUE"} for v in env_prev.values())
    targets = (("huggingface_hub.constants", "HF_HUB_OFFLINE"),
               ("transformers.utils.hub", "_is_offline_mode"),
               ("diffusers.utils.hub_utils", "HF_HUB_OFFLINE"),
               ("diffusers.loaders.lora_base", "HF_HUB_OFFLINE"))

    def _apply(value: bool) -> None:
        importlib.import_module("huggingface_hub.constants")    # hub 必改:确保已载
        for mod_name, attr in targets:
            mod = sys.modules.get(mod_name)
            if mod is not None and hasattr(mod, attr):
                setattr(mod, attr, value)
        # 缓存的 session 挂着联网适配器,须重建。hf_hub 1.x 把 reset_sessions 改名成 close_session
        # (0.x 只有前者、1.x 只有后者),两边都试;都没有就是 API 又变了,显式抛出别静默放过——
        # 放过的后果是"离线"只改了常量、session 仍走网络,离线语义悄悄失效。
        import huggingface_hub.utils as _hf_utils
        _reset = getattr(_hf_utils, "reset_sessions", None) or getattr(_hf_utils, "close_session", None)
        if _reset is None:
            raise RuntimeError(
                "huggingface_hub.utils 既无 reset_sessions 也无 close_session,无法重建 session;"
                "离线上下文会失效,请对照当前 hf_hub 版本修正 hf_offline()")
        _reset()

    for k in env_keys:
        os.environ[k] = "1"
    _apply(True)
    try:
        yield
    finally:
        for k, v in env_prev.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        _apply(orig)


_T = TypeVar("_T")


def load_local_first(load: Callable[[], _T], *, fetch: Optional[Callable[[], Any]] = None,
                     desc: str = "") -> _T:
    """引擎权重载入**唯一入口**:先纯本地载入;本地载入失败才兜底下载再载。

    1. ``hf_offline()`` 下调 ``load()``——本地齐全则零联网成功,断网/网络抖动都不影响;
    2. 失败(本地缺/残/坏)→ ``fetch()`` 补齐(非 HF 源:GDrive/NGC/单文件等);HF 源可不给
       ``fetch``——联网下 ``load()`` 本身即缺啥补啥(hub 断点续传,半截文件不当成可用);
    3. 联网重载;仍失败 → 显式抛错,链上本地那次的失败原因(铁律4)。

    为什么不能"先联网、失败再退离线":实测 hub 断网时每个文件先退避重试 5 次(单引擎白耗 30~110s),
    且 transformers 4.52.4 ``utils/hub.py`` 的断网回落分支 except 的是内置 ``ConnectionError``,
    接不住 hub 抛的 ``requests.exceptions.ConnectionError`` → 分词器类载入断网直接失败;gated 仓在线时
    还会因授权错误(非连接错误)不回落缓存。本地优先从根上绕开这三条。
    """
    try:
        with hf_offline():
            return load()
    except Exception as exc:  # noqa: BLE001 — 本地缺/残/坏 → 兜底下载
        local_err = repr(exc)
        logger.warning("本地载入失败,兜底下载后重载 %s: %s", desc, local_err,
                       layer="ENGINES", component="ModelFetch")
    # 兜底必须在 except 块**之外**:异常 traceback 引用失败那次的栈帧,帧里可能是已上卡的半成品
    # (如扩散管线先 .to(cuda) 再挂 LoRA 失败)——块内兜底会带着这块显存重载而 OOM。出块即释放,再回收。
    BaseModel._reclaim_memory()
    try:
        if fetch is not None:
            fetch()
        return load()
    except Exception as fetch_exc:  # noqa: BLE001
        raise RuntimeError(
            f"{desc or '模型'} 载入失败:本地载入失败({local_err});"
            f"兜底下载后重载仍失败({fetch_exc!r})") from fetch_exc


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


# 环境取消探针:子进程模式 infer 等结果时轮询它,命中即强杀子进程并抛出调用方指定的异常。
# 存 (check, exc):check 无参返回 bool;exc 是命中时抛的异常类。管线 runner 注册
# (ctx取消, JobCancelled),使基类无需 import scheduler 域即能让取消被 runner 正确归类为 cancelled。
# contextvar:asyncio.to_thread 会把上下文拷进执行线程,故 runner 线程内注册、同线程的 infer 可见。
_CANCEL_CTX: "contextvars.ContextVar" = contextvars.ContextVar("_engine_cancel", default=None)


@contextlib.contextmanager
def cancellation_scope(check: Callable[[], bool], exc: type = RuntimeError):
    """注册环境取消探针(见 _CANCEL_CTX)。``check`` 命中时,子进程模式的 infer 强杀子进程并抛 ``exc``。"""
    token = _CANCEL_CTX.set((check, exc))
    try:
        yield
    finally:
        _CANCEL_CTX.reset(token)


def _current_cancel():
    """返回当前环境 (check, exc);未注册则 (None, None)。"""
    v = _CANCEL_CTX.get()
    return v if v else (None, None)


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

    # 引擎分级(宪法铁律 5「引擎按设备分级,一律不常驻」,见 atelier-core docs/domains.md):
    # **载模型的引擎类须二选一声明**,静态执法在内核 atelier_core.discipline(变体根 python -m atelier_core.discipline src)。
    # · GPU 重引擎置 HEAVY_INFERENCE=True(本进程载权重上 GPU):__enter__ 只在管线上下文内放行;
    # · CPU 轻引擎置 CPU_ONLY=True(用推理框架跑 CPU):任何域可调,**强制**独立子进程(内存完美回收)
    #   且子进程屏蔽 GPU(CUDA_VISIBLE_DEVICES="",物理上碰不到显卡),须声明 RAM_GB。
    # 只调外部服务(ollama 等)的引擎两者皆不置。
    HEAVY_INFERENCE: bool = False
    CPU_ONLY: bool = False

    # CPU_ONLY 引擎子进程的峰值常驻内存(GB,实测填)。本机与生产同机,内存是和生产任务共享的资源。
    RAM_GB: float = 0.0

    # 专属依赖环境名。空=用当前解释器(默认,现有引擎一律不动);非空=该引擎的重依赖与主环境
    # **不可共存**(如 Qwen-Image-2.1 要 transformers>=5.17,而语音链钉死 4.52),
    # 其子进程改用 ``<变体根>/.venvs/<ENV>/`` 那套解释器与包。
    #
    # 成立的前提(缺一失效):
    #   · 引擎模块**顶层不得 import 重依赖**(torch/transformers/diffusers 等放方法内),
    #     否则父进程光是 import 引擎类就会炸;
    #   · 子环境须装 cloudpickle + atelier_core + torch(实例要在那边反序列化重建);
    #   · 入参/返回仍须纯数据(既有硬约束)。
    ENV: str = ""

    # 单实例峰值显存需求(GB,跨其占用的所有卡合计);0=未声明/轻量,不约束并发。
    # 用途:map_concurrent 据此判能否 per-card 复制多实例——若 > 单卡容量,该实例已属
    # 模型并行(自管多卡,如 TextErase/FireRedEdit),无法在同一批卡上复制 → 显式拒绝并发。
    VRAM_GB: float = 0.0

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
                free = _gpu_free_mb()
                if free is not None:
                    for i, mb in free.items():
                        if mb > best_mem:
                            best_mem, best = mb, i
                    return f"cuda:{best}"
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
        if self._is_loaded:
            return self
        if (self.HEAVY_INFERENCE and not _heavy_gate_open()
                and os.environ.get("GCP_ALLOW_HEAVY_OUTSIDE_PIPELINE") != "1"):
            raise RuntimeError(
                f"{type(self).__name__} 是重推理引擎(载权重上 GPU),只准在 task 管线"
                "上下文内使用(heavy_inference_scope)——域服务/handler 直调会与运行中"
                "的任务抢显卡。手工排障可显式设 GCP_ALLOW_HEAVY_OUTSIDE_PIPELINE=1 放行")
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
        if self._sp_proc is not None:
            self._sp_teardown()
            self._is_loaded = False
            return
        if self._is_loaded:
            self._release_resources()
            self._is_loaded = False
            self.model = None
            self._reclaim_memory()

    # ── 单次推理子进程模式(重引擎:故障隔离 + 完美回收)────────────────────────────
    def _subprocess_enabled(self) -> bool:
        """本引擎单次推理是否走子进程。SUBPROCESS_INFER 未声明(None)则取 HEAVY_INFERENCE。"""
        if self.CPU_ONLY:                   # CPU 轻引擎恒走子进程(内存回收 + 屏蔽 GPU)
            return True
        v = self.SUBPROCESS_INFER
        return self.HEAVY_INFERENCE if v is None else bool(v)

    def _enter_subprocess(self) -> None:
        """spawn 一个常驻子进程:把**未加载的 self**(cloudpickle)送进去在那边载模型,
        之后 infer() 走 RPC。子进程原生崩溃只隔离在子进程,父进程(task-worker)存活。"""
        import multiprocessing as _mp
        import multiprocessing.spawn as _mp_spawn
        import queue as _queue

        import cloudpickle

        mpctx = _mp.get_context("spawn")   # CUDA 必须 spawn
        req_q, res_q, log_q, ready_q = mpctx.Queue(), mpctx.Queue(), mpctx.Queue(), mpctx.Queue()
        # 跨环境:本引擎声明了 ENV 则子进程换解释器 + 换 site-packages(缺一不可,见 env_paths)
        child_py, child_sp = env_paths(self.ENV) if self.ENV else ("", "")

        self._in_worker = True                     # 子进程副本标记为"在 worker 内"→ 那边 __enter__ 进程内直载
        try:
            blob = cloudpickle.dumps(self)         # 此刻 self 无队列/未加载,可 pickle
        except Exception as e:                     # 显式失败(铁律#4):点名不可序列化,别抛裸 PicklingError
            self._in_worker = False
            raise RuntimeError(
                f"{type(self).__name__} 无法送进子进程:实例不可 pickle({e})。重引擎 __init__ "
                "只应存轻量配置,勿在其中建锁/文件句柄/CUDA handle 等不可序列化对象") from e
        self._in_worker = False

        # ⚠ multiprocessing 的 set_executable 是 **spawn 模块的全局状态**(实测:新建 context
        # 也读同一个),不是 per-context。故"设置→起进程→还原"必须在全局锁内做,
        # 否则两个不同 ENV 的引擎并发 spawn 会互相踩到对方的解释器。
        with _SPAWN_EXEC_LOCK:
            prev_exe = _mp_spawn.get_executable()
            if child_py:
                mpctx.set_executable(child_py)
            try:
                proc = mpctx.Process(
                    target=_mp_rpc_worker,
                    args=(blob, req_q, res_q, log_q, ready_q, child_sp, self.CPU_ONLY), daemon=False)
                proc.start()
            finally:
                if child_py:
                    mpctx.set_executable(prev_exe)
        if child_py:
            logger.info("%s: 子进程走专属环境 ENV=%s %s", type(self).__name__, self.ENV, child_py,
                        layer="ENGINES", component=type(self).__name__)
        self._sp_proc = proc
        self._sp_req_q, self._sp_res_q, self._sp_log_q = req_q, res_q, log_q
        # 单 worker 顺序处理:同实例多线程并发 infer 时,请求→响应须成对不交叉(否则结果错配)。
        # 契约(base doc:无状态则同实例可多线程 infer)靠此锁在子进程模式下续存——并发调用串行化。
        self._sp_lock = threading.Lock()

        # 日志中继线程:排空 log_q → reinject 回主进程(保真 + 落库 + SSE),复用 map_concurrent 的构件
        self._sp_stop_log = threading.Event()

        def _drain() -> None:
            while not self._sp_stop_log.is_set():
                try:
                    rec = log_q.get(timeout=0.2)
                except _queue.Empty:
                    continue
                if rec is None:
                    break
                with contextlib.suppress(Exception):
                    logger.reinject(rec)
            with contextlib.suppress(Exception):
                while True:
                    rec = log_q.get_nowait()
                    if rec is None:
                        break
                    logger.reinject(rec)

        self._sp_log_thread = threading.Thread(target=_drain, daemon=True)
        self._sp_log_thread.start()

        # 等子进程载模型就绪(或加载即崩)。载 FLUX 可 ~30s,故轮询 liveness 而非死等。
        while True:
            try:
                ok, err = ready_q.get(timeout=0.5)
                break
            except _queue.Empty:
                if not proc.is_alive():
                    rc = proc.exitcode
                    self._sp_teardown()
                    raise RuntimeError(
                        f"{type(self).__name__} 子进程加载即崩 rc={rc}(原生故障已隔离,task-worker 存活)")
        if not ok:
            self._sp_teardown()
            raise RuntimeError(f"{type(self).__name__} 子进程加载失败: {err}")
        self._is_loaded = True

    def _rpc_infer(self, args: tuple, kwargs: dict, quiet: bool, suppress_logs: bool,
                   cancelled: Optional[Callable[[], bool]] = None) -> Any:
        """把一次 infer 的参数送进子进程执行、取回结果(start/finish 日志在子进程内打、经队列中继)。

        锁串行化:单 worker 顺序处理,同实例多线程并发 infer 时请求→响应须成对,否则跨线程结果错配。
        取消:显式 ``cancelled`` 优先,否则用环境探针(cancellation_scope);命中即**强杀子进程**并抛
        环境指定异常(管线里=JobCancelled)——这才让"取消/卡死一个原生调用"真正可中断(进程内做不到)。
        """
        import queue as _queue
        if cancelled is not None:
            check, cexc = cancelled, RuntimeError
        else:
            check, cexc = _current_cancel()
        with self._sp_lock:
            self._sp_req_q.put((args, kwargs, quiet, suppress_logs))
            while True:
                try:
                    ok, payload = self._sp_res_q.get(timeout=0.5)
                    break
                except _queue.Empty:
                    if not self._sp_proc.is_alive():
                        rc = self._sp_proc.exitcode
                        self._sp_teardown()
                        self._is_loaded = False
                        raise RuntimeError(
                            f"{type(self).__name__} 推理子进程意外退出 rc={rc}"
                            "(原生崩溃已隔离,task-worker 存活,任务可重试)")
                    if check is not None and check():        # 任务取消/卡死:强杀子进程,立即脱身
                        self._sp_teardown(force=True)         # 子进程正忙/卡死,直接 terminate 不等优雅退出
                        self._is_loaded = False
                        raise (cexc or RuntimeError)(
                            f"{type(self).__name__} 推理已取消,子进程已强杀")
            if not ok:
                repr_exc, tb = payload
                raise RuntimeError(f"{type(self).__name__} 子进程推理失败: {repr_exc}\n{tb}")
            return payload

    def _sp_teardown(self, force: bool = False) -> None:
        """拆子进程:优雅(哨兵→join)或强杀(force=True,取消/卡死时直接 terminate);
        停日志线程;清队列/句柄(幂等)。"""
        import contextlib as _c
        proc = self._sp_proc
        if proc is None:
            return
        if force:
            with _c.suppress(Exception):
                proc.terminate()                  # 子进程正忙/卡死:不等优雅退出,直接杀
        else:
            with _c.suppress(Exception):
                if proc.is_alive():
                    self._sp_req_q.put(None)      # 请求循环退出哨兵(空闲子进程即刻退出)
            with _c.suppress(Exception):
                proc.join(timeout=10)
        with _c.suppress(Exception):
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5)
        # 停日志中继
        with _c.suppress(Exception):
            self._sp_stop_log.set()
            self._sp_log_q.put(None)
        with _c.suppress(Exception):
            self._sp_log_thread.join(timeout=3)
        # mp.Queue 有后台 feeder 线程:未排空即 join 会挂 → cancel 掉
        for _q in (self._sp_req_q, self._sp_res_q, self._sp_log_q):
            if _q is None:
                continue
            with _c.suppress(Exception):
                _q.cancel_join_thread()
        self._sp_proc = None
        self._sp_req_q = self._sp_res_q = self._sp_log_q = None

    # ── 批量并发(纯进程级:每卡一独立子进程,IPC 全焊进基类,调用方无感)────────────────
    @classmethod
    def map_concurrent(
        cls,
        items: Sequence[Any],
        work: Optional[Callable[[Self, Any], Any]] = None,
        *,
        max_cards: Optional[int] = None,
        cancelled: Callable[[], bool] = lambda: False,
        on_progress: Optional[Callable[[int, int], None]] = None,
        **init_kwargs: Any,
    ) -> list:
        """批量并发:每卡一**独立子进程**(spawn),父进程逐项派活、跑 ``work(engine, item)``,
        按 ``items`` 原序返回 ``[work 返回值]``。单次推理仍走 ``with cls() as e: e.infer(...)``。

        **调用方式(重要):直接 ``cls.map_concurrent(...)`` 类方法调用,切勿套在 ``with cls()`` 里。**
        本方法**自己在每卡子进程内载模型**;若外面再包 ``with cls() as e:``(``__enter__`` 会在
        主进程/RPC 子进程另载一份),不是省一次载入,而是**白多载一次**。需要跑两批(如 S05 合成 +
        语速修正)就**连调两次** ``cls.map_concurrent(...)``,各自起子进程、各自载,主进程零常驻模型。

        **纯进程级**:各卡进程有独立 CUDA 上下文 + Triton/Python 全局态 → 从根上免疫
        "跨线程 current-device / Triton 并发编译 / forward-hook 串台"这类线程竞态,任何引擎
        都能真多卡并行(不再有 ``_CONCURRENT_SAFE`` 之说)。``work=None`` 走默认(见 _mp_default_work)。

        **IPC 全部由基类承担、调用方无感**:
        · ``work`` 用 **cloudpickle** 序列化 → 调用方照常写捕获上下文的闭包(``lambda engine,
          item: ...``),无需改顶层函数;
        · item / 返回值经队列自动跨进程传递(须可 pickle——普通 dict/list/str/数组均可);
        · 子进程生命周期日志经队列中继回主进程 ``logger.reinject``(保真 layer/component/phase + 落库 + SSE);
        · 加载**跨进程串行化**(mp 锁),避免各进程同时解包权重撑爆 tmpfs、或同时抢显存(载完即放锁、推理并行);
        · **内置聚合 live 进度**:每收一项发一条 ``logger.progress``(SSE 实时"批量并发 X/N",key 按
          类名稳定、收口清行;不落 hub_logs)——所有批量调用自动带进度条,无需各接。``on_progress``
          回调另留给需驱动**任务级**进度的调用方(如 S05→ctx.update);二者都在主进程,不跨进程;
        · 重引擎闸在子进程内开 ``heavy_inference_scope``;异常经队列回传、在主进程抛出。

        **唯一约束**(进程内存隔离的硬事实,非本类可绕):``work`` 要把每项结果 **return** 出来
        (基类原序交回),别指望"在 worker 里原地改共享对象"——那改的是子进程副本、传不回来。
        ``cls.__init__`` 须接受 ``device_id``;``item``/返回值须可 pickle。

        **显存闸**:子类声明 ``VRAM_GB``(单实例峰值)后,若 > 单卡容量即模型并行的单实例引擎
        (自管多卡),无法 per-card 复制 → 本方法**抛 RuntimeError 拒绝并发**,须改用单次 ``infer()``。
        """
        import multiprocessing as _mp
        import multiprocessing.spawn as _mp_spawn
        import queue as _queue
        from multiprocessing.connection import wait as _mp_wait

        import cloudpickle

        n = len(items)
        if n == 0:
            return []

        try:
            import torch
            ngpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
        except Exception:  # noqa: BLE001
            ngpu = 0
        k = ngpu if max_cards is None else min(max_cards, ngpu)
        k = max(1, k)
        device_ids: list[Optional[int]] = list(range(k)) if ngpu else [None]

        # 显存闸:单实例峰值显存 > 单卡容量 = 模型并行的单实例引擎(自管多卡,如 TextErase/
        # FireRedEdit)——各实例已吃掉多张卡,无法在同一批卡上 per-card 复制多实例。显式拒绝
        # 并发(铁律#4:前置条件缺失就抛清晰错,不静默兜底),令调用方走单次 infer()。
        if ngpu and cls.VRAM_GB > 0:
            import torch   # ngpu>0 已保证可导入;显式再导让静态检查确定其绑定
            cap_gb = min(
                torch.cuda.get_device_properties(d).total_memory for d in device_ids
            ) / (1024 ** 3)
            if cls.VRAM_GB > cap_gb:
                raise RuntimeError(
                    f"{cls.__name__} 单实例显存需求 {cls.VRAM_GB:.0f}G > 单卡容量 {cap_gb:.0f}G"
                    f"(模型并行·自管多卡),不支持并发复制;"
                    f"请用 `with {cls.__name__}() as e: e.infer(...)` 单实例调用")

        work_blob = cloudpickle.dumps(work)   # 闭包也能送进子进程(标准 pickle 送不了 lambda)
        mpctx = _mp.get_context("spawn")       # CUDA 必须 spawn(fork 带不动 CUDA 上下文)
        # 跨环境:声明了 ENV 则各 worker 换解释器 + 换 site-packages(与单次推理路径同一机制)
        child_py, child_sp = env_paths(cls.ENV) if getattr(cls, "ENV", "") else ("", "")
        load_lock = mpctx.Lock()   # 跨进程加载串行:防各进程同时解包权重撑爆 tmpfs + 同时抢显存

        # **父进程逐项派活**(每 worker 一条独立 Pipe;worker 做完**同步**回传结果再收下一项)。
        # 不用所有 worker 共享的 mp.Queue 抢活,实录/实测三处缺陷:①非阻塞 get 在另一进程持读锁时
        # 立即抛 Empty → worker 误判收工正常退出、另一卡独跑到底(生产 IndexTTS ~5% 批次);②共享队列
        # 的读/写锁是跨进程信号量,进程持锁时被杀(OOM SIGKILL / 原生崩溃撞上 feeder 线程写)即永不释放,
        # 其余 worker 取不到活或退出挂死;③结果经 feeder 线程异步写出,worker 做完一项紧接着下一项崩溃
        # → 上一项结果随之丢失、被连坐重排。派活模型下:无共享锁、结果落管道才领下一项、父进程确知每个
        # worker 手上是哪一项;并用 connection.wait 同时监听结果与进程退出句柄,worker 一死即刻侦知。
        slots: list[Optional[dict]] = [None] * len(device_ids)
        log_qs: list[Any] = []                  # 每 worker 一条日志队列(死进程攥不住别人的锁)
        retired_qs: list[Any] = []              # 已死 worker 的日志队列:中继线程排空后关闭回收
        log_lock = threading.Lock()

        def _spawn(wid: int) -> dict:                   # 起(或重启)第 wid 张卡的 worker
            dev = device_ids[wid]
            free_before = (_gpu_free_mb() or {}).get(dev) if dev is not None else None
            parent_conn, child_conn = mpctx.Pipe()
            log_q = mpctx.Queue()
            with log_lock:
                log_qs.append(log_q)
            # set_executable 是 spawn 模块全局状态(非 per-context)→ 设置+还原必须在锁内,
            # 否则并发起不同 ENV 的引擎会互相踩(与 _enter_subprocess 同一处理)。
            with _SPAWN_EXEC_LOCK:
                prev_exe = _mp_spawn.get_executable()
                if child_py:
                    mpctx.set_executable(child_py)
                try:
                    p = mpctx.Process(
                        target=_mp_worker,
                        args=(cls, device_ids[wid], init_kwargs, work_blob, child_conn,
                              log_q, load_lock, child_sp),
                        daemon=False)
                    p.start()
                finally:
                    if child_py:
                        mpctx.set_executable(prev_exe)
            child_conn.close()                          # 父端不持子端:子进程死 → 父端 recv 得 EOF
            return {"p": p, "conn": parent_conn, "log_q": log_q, "ready": False, "busy": None,
                    "free_before": free_before}

        for w in range(len(device_ids)):
            slots[w] = _spawn(w)

        # 日志中继线程:排空各 worker 日志队列 → reinject 回主进程(保真 layer/component/phase + 落库 + SSE)
        stop_log = threading.Event()

        def _drain_q(q: Any) -> bool:
            got_any = False
            while True:
                try:
                    rec = q.get_nowait()
                except (_queue.Empty, OSError, ValueError):
                    return got_any
                got_any = True
                if rec is not None:
                    with contextlib.suppress(Exception):
                        logger.reinject(rec)

        def _drain_once() -> bool:
            with log_lock:
                qs, dead_qs = list(log_qs), list(retired_qs)
            got_any = any([_drain_q(q) for q in qs])
            for q in dead_qs:                   # 死 worker 的队列:排空残留后关闭,防长批反复重启泄漏 fd/信号量
                _drain_q(q)
                with contextlib.suppress(Exception):
                    q.close()
                with log_lock:
                    retired_qs.remove(q)
                    log_qs.remove(q)
            return got_any

        def _drain_logs() -> None:
            while not stop_log.is_set():
                if not _drain_once():
                    time.sleep(0.1)
            _drain_once()                     # 收尾再排空一次,别落下已入队的行

        log_thread = threading.Thread(target=_drain_logs, daemon=True)
        log_thread.start()

        results: list[Any] = [None] * n
        got = [False] * n                       # idx 已收口(有结果/放弃)
        pending = collections.deque(range(n))   # 待派发(重排项插队首,先补丢失的)
        first_error: Optional[tuple] = None
        stopping = False                        # 取消/出错:不再派新活,等在途项收尾
        collected = 0
        # **故障恢复策略**:worker 一死,只查两项——该卡硬件还在(nvidia-smi 能查到)、剩余显存够再载一份
        # (需求 = 该卡首次载入实测占用 与 声明 VRAM_GB 取大)。
        # · 两项达标 → 在途项推回队首 + 重启该卡;
        # · 硬件查不到 → 该卡下线,在途项推回给余卡;全部卡下线 → 显式失败;
        # · 硬件在但显存不够(多为别的任务临时占着)→ 该卡进"等显存":只要队列里还有待派项就每
        #   _VRAM_POLL_S 秒轮询一次,够了立即重启接活;不下线、不失败,队列空了自然停止轮询。
        # CPU worker(device=None)不查,直接重启。
        footprint_mb: dict[int, int] = {}       # 卡 → 首次载入实测占用(载前空闲 − 就绪后空闲)
        waiting: dict[int, float] = {}          # 等显存的卡 → 上次打"仍在等"日志的时刻
        _VRAM_POLL_S = 5.0
        _WAIT_LOG_S = 60.0

        def _card_state(w: int) -> tuple[str, str]:
            """→ ("ok"|"gone"|"low", 说明)。"""
            dev = device_ids[w]
            if dev is None:
                return "ok", "cpu"
            free = _gpu_free_mb()
            if free is None or dev not in free:
                return "gone", "nvidia-smi 查不到该卡(硬件/驱动异常)"
            need = max(int(cls.VRAM_GB * 1024), footprint_mb.get(w, 0))
            if free[dev] < need:
                return "low", f"剩余显存 {free[dev]}MiB < 需求 {need}MiB"
            return "ok", f"剩余显存 {free[dev]}MiB ≥ 需求 {need}MiB"

        def _dispatch(st: dict) -> None:        # 给已就绪且空闲的 worker 派下一项
            if stopping or not st["ready"] or st["busy"] is not None or not pending:
                return
            idx = pending.popleft()
            try:
                st["conn"].send((idx, items[idx]))
                st["busy"] = idx
            except (OSError, EOFError, BrokenPipeError):
                pending.appendleft(idx)         # 该 worker 已死:退回待派,死亡由退出句柄处理

        def _on_msg(w: int, st: dict, msg: tuple) -> None:
            nonlocal first_error, stopping, collected
            idx, ok, payload = msg
            if idx == "ready":
                st["ready"] = True
                dev = device_ids[w]
                if dev is not None and w not in footprint_mb and st["free_before"] is not None:
                    after = (_gpu_free_mb() or {}).get(dev)
                    if after is not None:
                        footprint_mb[w] = max(0, st["free_before"] - after)
                return
            if idx == "load_error":             # worker 加载/进入失败(Python 层异常,非崩溃)
                first_error = first_error or payload
                stopping = True
                return
            st["busy"] = None
            if got[idx]:
                return
            got[idx] = True
            collected += 1
            if ok:
                results[idx] = payload
            else:
                first_error = first_error or payload
                stopping = True
            # 内置聚合 live 进度(SSE 实时,不落 hub_logs):所有 map_concurrent 批量自动带进度条,
            # 调用方无需各接一遍。key 按类名稳定 → 前端原地更新同一行。on_progress 回调另留给
            # 需驱动任务级进度的调用方(如 S05→ctx.update)。
            logger.progress(f"批量并发 {collected}/{n}", layer="ENGINES",
                            component=cls.__name__, key=f"mapconc:{cls.__name__}",
                            frac=collected / n)
            if on_progress is not None:
                with contextlib.suppress(Exception):
                    on_progress(collected, n)

        def _on_death(w: int, st: dict) -> None:
            ec = st["p"].exitcode
            lost = st["busy"]
            with contextlib.suppress(Exception):
                st["conn"].close()
            with log_lock:
                retired_qs.append(st["log_q"])  # 交中继线程排空残留日志后关闭
            slots[w] = None
            where = f"worker#{w}(cuda:{device_ids[w]})"
            if lost is not None and not got[lost] and not stopping:
                pending.appendleft(lost)           # 在途项推回队首(无论本卡是否重启,余卡也能接)
                what = f"在途 item#{lost} 已推回队列"
            else:
                what = "无在途项(空闲/载入中)"
            if stopping or collected >= n:
                return                             # 取消/出错/收齐 → 不再重启
            state, why = _card_state(w)
            if state == "ok":
                slots[w] = _spawn(w)               # 硬件在 + 显存够 → 重启该卡
                logger.warning("map_concurrent(%s): %s猝死 exitcode=%s,%s;%s → 重启该卡",
                               cls.__name__, where, ec, what, why, layer="ENGINES", component=cls.__name__)
            elif state == "low":
                waiting[w] = time.monotonic()      # 显存暂不够 → 等显存,主循环轮询
                logger.warning("map_concurrent(%s): %s猝死 exitcode=%s,%s;%s → 等显存(每%.0fs轮询)",
                               cls.__name__, where, ec, what, why, _VRAM_POLL_S,
                               layer="ENGINES", component=cls.__name__)
            else:
                logger.error("map_concurrent(%s): %s猝死 exitcode=%s,%s;%s → 该卡下线",
                             cls.__name__, where, ec, what, why, layer="ENGINES", component=cls.__name__)

        def _poll_waiting() -> None:
            """等显存的卡:队列有待派项才查;够了重启,卡没了下线,仍不够则每 _WAIT_LOG_S 打一行。"""
            if not pending or stopping:
                return
            for w in list(waiting):
                state, why = _card_state(w)
                where = f"worker#{w}(cuda:{device_ids[w]})"
                if state == "ok":
                    del waiting[w]
                    slots[w] = _spawn(w)
                    logger.warning("map_concurrent(%s): %s 显存已够(%s)→ 重启该卡接活",
                                   cls.__name__, where, why, layer="ENGINES", component=cls.__name__)
                elif state == "gone":
                    del waiting[w]
                    logger.error("map_concurrent(%s): %s 等显存期间%s → 该卡下线",
                                 cls.__name__, where, why, layer="ENGINES", component=cls.__name__)
                elif time.monotonic() - waiting[w] >= _WAIT_LOG_S:
                    waiting[w] = time.monotonic()
                    logger.warning("map_concurrent(%s): %s 仍在等显存:%s,待派 %d 项",
                                   cls.__name__, where, why, len(pending),
                                   layer="ENGINES", component=cls.__name__)

        last_poll = 0.0
        try:
            while collected < n:
                if cancelled() and not stopping:
                    stopping = True
                live = [(w, st) for w, st in enumerate(slots) if st is not None]
                if stopping and all(st["busy"] is None for _, st in live):
                    break                              # 取消/出错且无在途 → 收工
                if waiting and time.monotonic() - last_poll >= _VRAM_POLL_S:
                    last_poll = time.monotonic()
                    _poll_waiting()
                    live = [(w, st) for w, st in enumerate(slots) if st is not None]
                if not live:
                    if not waiting:                    # 未收齐、无活卡、也无卡在等显存 → 显式失败
                        first_error = first_error or (
                            f"全部卡已下线(硬件/驱动查不到),剩 {n - collected}/{n} 项未完成", "")
                        break
                    time.sleep(0.5)                    # 全部卡都在等显存:不失败,继续轮询
                    continue
                ready = set(_mp_wait([st["conn"] for _, st in live]
                                     + [st["p"].sentinel for _, st in live], timeout=0.5))
                for w, st in live:
                    dead = st["p"].sentinel in ready
                    if st["conn"] in ready or dead:
                        # 先收完管道里已到的消息(进程死前可能已回传结果),再判死亡
                        try:
                            while st["conn"].poll():
                                _on_msg(w, st, st["conn"].recv())
                        except (EOFError, OSError):
                            dead = True
                    if dead or not st["p"].is_alive():
                        st["p"].join(timeout=5)
                        _on_death(w, st)
                    else:
                        _dispatch(st)
                for st in slots:                       # 新重启的 worker 就绪前 _dispatch 自然跳过
                    if st is not None:
                        _dispatch(st)
        finally:
            logger.progress("", layer="ENGINES", component=cls.__name__,
                            key=f"mapconc:{cls.__name__}", done=True)   # 收口清除该 live 行
            live_st = [st for st in slots if st is not None]
            for st in live_st:                         # 收工哨兵
                with contextlib.suppress(Exception):
                    st["conn"].send(None)
            for st in live_st:
                st["p"].join(timeout=30)
            for st in live_st:
                if st["p"].is_alive():
                    st["p"].terminate()
                with contextlib.suppress(Exception):
                    st["conn"].close()
            stop_log.set()
            log_thread.join(timeout=5)
            # mp.Queue 有后台 feeder 线程:残留缓冲会让本进程退出时卡在 feeder join 上。
            # cancel_join_thread 令 feeder 不阻塞退出;成功路径队列已排空,此调用无害。
            for _q in log_qs:
                with contextlib.suppress(Exception):
                    _q.cancel_join_thread()
                with contextlib.suppress(Exception):
                    _q.close()

        if first_error is not None:
            msg, tb = first_error if isinstance(first_error, tuple) else (str(first_error), "")
            raise RuntimeError(f"map_concurrent 子进程失败: {msg}\n{tb}")
        return results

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
        eng = self.__class__.__name__
        desc = self._describe_infer(args, kwargs)
        op_id = uuid.uuid4().hex[:8]   # 与收口行精确配对(结构化 phase,不猜文本)
        if not quiet:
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
            if not quiet:
                logger.info("执行完成,耗时 %.2f 秒 %s", elapsed, summary,
                            layer="ENGINES", component=eng, phase=f"infer:finish:{op_id}")
            if self._RECLAIM_AFTER_INFER:
                with contextlib.suppress(Exception):
                    self._reclaim_memory()

    @abc.abstractmethod
    def _infer_impl(self, *args: Any, **kwargs: Any) -> _R:
        """具体推理逻辑。【强制】无状态:禁改 self,仅局部变量。"""


_ENV_BUILD_LOCK = threading.Lock()


def _resolve_env(env: str) -> tuple[str, str] | None:
    """环境名 → (解释器, site-packages);未就绪返回 None。约定位置 ``<变体根>/.venvs/<env>/``。"""
    base = Path(__file__).resolve().parents[2] / ".venvs" / env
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
        from .build_envs import build as _build_env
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


# ── 进程级并发的模块级构件(须 top-level 才可被 spawn 子进程 import/pickle)──────────

def _mp_default_work(engine: "BaseModel", item: Any) -> Any:
    """默认 work:直接调 engine.infer。item 为 dict→关键字、tuple/list→位置、否则单参。"""
    if isinstance(item, dict):
        return engine.infer(**item)
    if isinstance(item, (tuple, list)):
        return engine.infer(*item)
    return engine.infer(item)


class _MpQueueLogHandler(logging.Handler):
    """子进程日志 handler:把记录压成 dict 投进 mp 队列,主进程排空后 ``logger.reinject``。
    只转普通记录,跳过 ``console_only``(心跳刷屏行,不该落库/入流)。"""

    def __init__(self, q: Any) -> None:
        super().__init__()
        self._q = q

    def emit(self, record: logging.LogRecord) -> None:
        if getattr(record, "console_only", False):
            return
        try:
            self._q.put({
                "ts": record.created,
                "level": record.levelname,
                "layer": getattr(record, "layer", "") or "",
                "component": getattr(record, "component", "") or "",
                "message": record.getMessage(),
                "phase": getattr(record, "phase", "") or "",
            })
        except Exception:  # noqa: BLE001
            pass


def _gpu_free_mb() -> Optional[dict[int, int]]:
    """nvidia-smi 查各卡真实空闲显存(MiB):{卡号: 空闲}。查询失败(无驱动/驱动挂/超时)返回 None。
    不经 torch → 不在调用进程里建 CUDA 上下文。卡号按 nvidia-smi 顺序(与 _get_best_device 同一假设)。"""
    try:
        import subprocess
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free",
                            "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=5)
        if r.returncode != 0:
            return None
        out: dict[int, int] = {}
        for line in r.stdout.strip().splitlines():
            idx, mb = (x.strip() for x in line.split(","))
            out[int(idx)] = int(mb)
        return out
    except Exception:  # noqa: BLE001
        return None


def _mp_worker(cls: type, device_id: Optional[int], init_kwargs: dict,
               work_blob: bytes, conn: Any, log_q: Any, load_lock: Any,
               site_dir: str = "") -> None:
    """spawn 子进程入口:独占一张卡,**逐项收父进程派的活**、跑 ``work(engine, item)``,同步回传。

    协议(独立 Pipe,无跨 worker 共享锁):载完发 ``("ready",…)``;收 ``(idx, item)`` → 回
    ``(idx, ok, payload)``;收 ``None`` = 收工。``Connection.send`` 同步写入管道,**结果落管道后
    才收下一项** → 下一项崩溃不会连带丢上一项结果。加载失败回 ``("load_error", False, (repr, tb))``。
    进程隔离 = 各有自己的 CUDA 上下文 + Triton/Python 全局态,免疫线程级竞态。
    ``work`` 经 cloudpickle 传入(支持闭包);加载在 ``load_lock`` 下跨进程串行(载完即放锁,
    推理并行);日志摘掉本进程控制台、改经 mp 队列中继回主进程(避免双份 + 保真落库/SSE)。

    ``site_dir`` 非空 = 该引擎声明了专属依赖环境,须在反序列化前换 site-packages
    (与 _mp_rpc_worker 同理,见 _rebind_site_packages)。
    """
    if site_dir:                    # 跨环境:必须在 import cloudpickle / 反序列化实例**之前**换路径,
        _rebind_site_packages(site_dir)   # 否则引擎模块的重依赖会从父环境解析(见该函数文档)
    import traceback

    import cloudpickle

    # 日志:摘子进程控制台(父进程 reinject 会再进控制台/库/流,别双份),装队列转发
    with contextlib.suppress(Exception):
        logger.detach_console()
    root = logging.getLogger(logger.ROOT)
    root.addHandler(_MpQueueLogHandler(log_q))
    root.setLevel(logging.INFO)

    work = cloudpickle.loads(work_blob)
    wf = work if work is not None else _mp_default_work
    engine = None
    try:
        if device_id is not None and device_id >= 0:
            with contextlib.suppress(Exception):
                import torch
                torch.cuda.set_device(device_id)
        # 子进程专为本批推理而生,父进程本在管线上下文内 → 开重引擎闸放行
        with heavy_inference_scope():
            # 加载跨进程串行(防同时解包权重撑爆 tmpfs + 同时抢显存);载完即放锁,推理并行
            with load_lock:
                engine = cls(device_id=device_id, **init_kwargs)   # type: ignore[call-arg]
                engine._in_worker = True   # 已在子进程内:__enter__/infer 走进程内路径,不嵌套 spawn
                engine.__enter__()
            conn.send(("ready", True, None))
            try:
                while True:
                    try:
                        msg = conn.recv()
                    except EOFError:                # 父进程已关管道 → 收工
                        break
                    if msg is None:                 # 收工哨兵
                        break
                    idx, item = msg
                    try:
                        out = (idx, True, wf(engine, item))
                    except Exception as exc:  # noqa: BLE001
                        out = (idx, False, (repr(exc), traceback.format_exc()))
                    try:
                        conn.send(out)
                    except (OSError, EOFError):     # 父端已关:收工
                        break
                    except Exception as exc:  # noqa: BLE001 —— 结果不可 pickle:显式回错,不静默丢
                        conn.send((idx, False, (f"work 返回值无法跨进程传回: {exc!r}",
                                                traceback.format_exc())))
            finally:
                engine.release()
    except Exception as exc:  # noqa: BLE001 —— 加载/进入失败:报全局错误标记
        with contextlib.suppress(Exception):
            conn.send(("load_error", False, (repr(exc), traceback.format_exc())))


def _mp_rpc_worker(self_blob: bytes, req_q: Any, res_q: Any,
                   log_q: Any, ready_q: Any, site_dir: str = "", hide_gpu: bool = False) -> None:
    """单次推理子进程入口:载入送来的(未加载)引擎实例,常驻服务 infer 请求。

    与 _mp_worker(批量)的区别:这里是**一个常驻实例 + RPC 循环**——模型每 context 只载一次、
    多次 infer 复用。实例已在父进程标 _in_worker=True → 这里 __enter__/infer 走进程内路径
    (不再嵌套 spawn)。原生崩溃(SIGABRT)直接带走本子进程,父进程从 res_q 超时+liveness 侦测到、
    抛干净错误,task-worker 存活。
    """
    if hide_gpu:                    # CPU_ONLY:在任何 CUDA 初始化之前屏蔽显卡 → 本进程物理上碰不到 GPU
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if site_dir:                    # 跨环境:必须在 import cloudpickle / 反序列化实例**之前**换路径,
        _rebind_site_packages(site_dir)   # 否则引擎模块的重依赖会从父环境解析(见该函数文档)
    import traceback

    import cloudpickle

    # 日志:摘子进程控制台(父进程 reinject 再进控制台/库/流,别双份),装队列转发
    with contextlib.suppress(Exception):
        logger.detach_console()
    root = logging.getLogger(logger.ROOT)
    root.addHandler(_MpQueueLogHandler(log_q))
    root.setLevel(logging.INFO)

    engine = None
    try:
        engine = cloudpickle.loads(self_blob)
        engine._in_worker = True                 # 双保险:进程内路径,不嵌套 spawn
        # 父进程本在管线上下文内(重引擎闸已开)→ 子进程内也开闸放行
        with heavy_inference_scope():
            engine.__enter__()                   # 在本子进程内载模型上 GPU
            ready_q.put((True, None))            # 通知父进程:就绪
            while True:
                req = req_q.get()                # 阻塞等下一次推理请求
                if req is None:                  # 退出哨兵
                    break
                args, kwargs, quiet, suppress_logs = req
                try:
                    out = engine.infer(*args, suppress_logs=suppress_logs, quiet=quiet, **kwargs)
                    res_q.put((True, out))
                except Exception as exc:  # noqa: BLE001
                    res_q.put((False, (repr(exc), traceback.format_exc())))
    except Exception as exc:  # noqa: BLE001 —— 加载/进入失败:经 ready_q 报错
        with contextlib.suppress(Exception):
            ready_q.put((False, f"{exc!r}\n{traceback.format_exc()}"))
    finally:
        if engine is not None:
            with contextlib.suppress(Exception):
                engine.release()
