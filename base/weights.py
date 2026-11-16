"""权重:权重根目录(models_dir)、各源兜底下载(GDrive/HF/HTTP 分段)、HF 真离线上下文、本地优先载入唯一入口。"""

from __future__ import annotations

import logging
import contextlib
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, TypeVar

logger = logging.getLogger(__name__)

from .device import reclaim_memory


def runtime_root() -> Path:
    raw = os.environ.get('ATELIER_ROOT', '').strip()
    return Path(raw).expanduser().resolve() if raw else Path.cwd()


def models_dir() -> Path:
    raw = os.environ.get('GCP_MODELS_DIR', '').strip()
    return Path(raw).expanduser().resolve() if raw else (runtime_root() / 'models')


def fetch_gdrive(file_id: str, dest: Path, *, desc: str = "") -> None:
    """引擎自管权重下载 —— 从 Google Drive 拉大文件到 dest(gdown 处理大文件确认页;
    原子:先写 .part 再 rename,避免半截文件被当成已就绪)。缺权重的引擎自己调。"""
    import gdown
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    logger.info("自动下载权重(GDrive)%s → %s", desc or file_id, dest, extra={'layer': "ENGINES", 'component': "ModelFetch"})
    gdown.download(id=file_id, output=str(tmp), quiet=False)
    if not tmp.exists() or tmp.stat().st_size == 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"GDrive 权重下载失败: {desc or file_id}")
    tmp.rename(dest)
    logger.info("权重下载完成 → %s", dest, extra={'layer': "ENGINES", 'component': "ModelFetch"})


def fetch_hf(repo_id: str, filename: str, dest_dir: Path, *, desc: str = "") -> Path:
    """引擎自管权重下载 —— 从 HuggingFace 拉单文件到 dest_dir,返回落地路径。
    gated 仓(如 pyannote/FLUX)需环境有 HUGGINGFACE_TOKEN 且已在 HF 接受许可。"""
    from huggingface_hub import hf_hub_download
    Path(dest_dir).mkdir(parents=True, exist_ok=True)
    logger.info("自动下载权重(HF)%s %s/%s", desc, repo_id, filename, extra={'layer': "ENGINES", 'component': "ModelFetch"})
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
    logger.info("自动下载权重(分段 ×%d)%s %.1fG → %s", len(state["segs"]), desc or url, total / 1e9, dest, extra={'layer': "ENGINES", 'component': "ModelFetch"})
    # 预分配。Windows 上 os.ftruncate/os.pwrite 不可用(那是 POSIX 专属),
    # 所以这里用带偏移的普通文件写:每段一个独立句柄,share 同一个文件不同偏移。
    with open(part, "wb") as fh:
        fh.truncate(total)
    lock = threading.Lock()
    errors: list[str] = []

    def work(i: int) -> None:
        _, end, pos = state["segs"][i]
        with open(part, "r+b") as fh:
            for attempt in range(1, 21):
                if pos >= end:
                    return
                try:
                    with requests.get(url, headers={"Range": f"bytes={pos}-{end - 1}"}, stream=True, timeout=60) as r:
                        if r.status_code != 206:
                            raise RuntimeError(f"HTTP {r.status_code}")
                        for b in r.iter_content(8 << 20):
                            fh.seek(pos)
                            fh.write(b)
                            pos += len(b)
                            with lock:
                                state["segs"][i][2] = pos
                    return
                except Exception as e:  # noqa: BLE001 —— 网络抖动:从断点重连,20 次仍败才算失败
                    logger.warning("分段 %d 第 %d 次中断:%s", i, attempt, str(e)[:120], extra={'layer': "ENGINES", 'component': "ModelFetch"})
                    time.sleep(5)
        errors.append(f"分段 {i} 重试 20 次仍失败")

    threads = [threading.Thread(target=work, args=(i,), daemon=True) for i in range(len(state["segs"]))]
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        time.sleep(15)
        with lock:
            state_f.write_text(json.dumps(state))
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
    logger.info("权重下载并校验通过 → %s", dest, extra={'layer': "ENGINES", 'component': "ModelFetch"})
    return dest


#: Atelier 模型镜像:上游发布渠道失效的权重在这里有一份带 sha256 的原样搬运。
#:
#: 主镜像在 **GitLab** ``AtelierAll/Models`` 的 generic package 里,走公网 CDN;
#: 自建 Gitea 只做兜底 —— 它的出网要花流量钱,只有在主镜像拿不到时才允许退过去。
#: 顺序就是这两条,别再往后加"历史 GitHub 镜像":``NomadAnget/atelier-models``
#: 这个账号已经不存在,加进链路只会白等一轮 404。
MODELS_MIRROR = "https://gitlab.com/api/v4/projects/88934168/packages/generic/atelier-models/model-artifacts/"
MODELS_MIRROR_FALLBACK = "https://atelier.hurcaguari.top/Atelier/meta-models/releases/download/model-artifacts/"


def fetch_model(asset: str, dest: Path, sha256: str, *, size: Optional[int] = None,
                desc: str = "") -> Path:
    """引擎自管权重下载 —— 从 Atelier 模型镜像取单个文件:分段下载 + sha256 校验。

    上游发布链接失效时(如 SHAS 多语言分类头的 Google Drive 已 404)这是首选兜底;
    镜像公开、匿名直链、不需要任何令牌。

    取源顺序:**GitLab 主镜像 → Gitea 兜底**。每个源都做 sha256 校验,换源不会放过坏文件;
    主镜像拿不到才动 Gitea(那条路要花流量钱,能不用就不用)。
    """
    last: Exception | None = None
    for base in (MODELS_MIRROR, MODELS_MIRROR_FALLBACK):
        try:
            return fetch_http_segmented(base + asset, dest, sha256, size=size, desc=desc or asset)
        except Exception as exc:  # noqa: BLE001 —— 换下一个镜像
            last = exc
            logger.warning("镜像取权重失败,换下一个源 %s: %s", base, str(exc)[:200],
                           extra={'layer': "ENGINES", 'component': "ModelFetch"})
    raise RuntimeError(f"所有权重镜像都取不到 {asset}: {last!r}") from last


#: NGC 模型目录(公开模型可匿名下载)。
#: NeMo 的 ``from_pretrained`` 会把地址拼成 ``versions/1.0/files/<模型名>.nemo``;
#: 但真实版本与文件名是服务端登记的(``nvidia/nemo/langid_ambernet`` 实际是
#: ``1.12.0`` / ``ambernet.nemo``),于是那条兜底永远 404 —— 报错表现为
#: ``ValueError: Not able to download url right now, please try again.``。
#: 这里改成先查目录元数据再下载,服务端改版本号/文件名都不会失效。
NGC_MODELS = "https://api.ngc.nvidia.com/v2/models"


def _ngc_pick_version(meta: dict) -> str:
    """从 NGC 模型元数据里取最新版本号。

    新版接口在 ``model.latestVersionIdStr`` 给版本;老版只列 ``modelVersions``,
    取第一条(UPDATE 时间倒序)。都没有则返回空串,由调用方报错。
    """
    model = meta.get("model") or {}
    version = str(model.get("latestVersionIdStr") or "").strip()
    if version:
        return version
    for item in meta.get("modelVersions") or []:
        value = str((item or {}).get("versionId") or "").strip()
        if value:
            return value
    return ""


def fetch_ngc(org: str, team: str, name: str, dest: Path, *, desc: str = "",
              timeout: float = 120.0) -> Path:
    """引擎自管权重下载 —— 从 NGC 模型目录直接取(如 NeMo 的 ``.nemo``)。

    版本号与文件名**都从服务端读**,不写死在代码里:先查最新版本,再列该版本的文件,
    按服务端给的文件名下载并校验字节数。这样上游升级版本、或把文件改名,都不会让
    最终用户卡在一条 404 上。
    """
    base = f"{NGC_MODELS}/{org}/{team}/{name}"
    meta = requests.get(base, timeout=timeout)
    if meta.status_code != 200:
        raise RuntimeError(f"NGC 目录不可用: {org}/{team}/{name} -> HTTP {meta.status_code}")
    version = _ngc_pick_version(meta.json())
    if not version:
        raise RuntimeError(f"NGC 上没有 {org}/{team}/{name} 的可用版本")
    listing = requests.get(f"{base}/versions/{version}/files", timeout=timeout)
    if listing.status_code != 200:
        raise RuntimeError(f"NGC 文件清单不可用: {name} {version} -> HTTP {listing.status_code}")
    files = listing.json().get("modelFiles") or []
    if not files:
        raise RuntimeError(f"NGC {name} {version} 没有可下载文件")
    entry = files[0]
    path = str(entry.get("path") or "").strip("/")
    if not path:
        raise RuntimeError(f"NGC {name} {version} 的文件清单缺路径")
    size = int(entry.get("sizeInBytes") or 0)
    url = f"{base}/versions/{version}/files/{path}"

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = Path(str(dest) + ".part")
    logger.info("从 NGC 下载权重 %s %s (%.1f MB) → %s", desc or name, version,
                size / 1e6 if size else 0.0, dest,
                extra={'layer': "ENGINES", 'component': "ModelFetch"})
    got = 0
    with requests.get(url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        with open(part, "wb") as fh:
            for chunk in resp.iter_content(8 << 20):
                if chunk:
                    fh.write(chunk)
                    got += len(chunk)
    if size and got != size:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"NGC 权重不完整: {path} 期望 {size} 实得 {got} 字节")
    part.rename(dest)
    logger.info("NGC 权重就绪 → %s", dest, extra={'layer': "ENGINES", 'component': "ModelFetch"})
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
                     desc: str = "", verify: Optional[Callable[[_T], None]] = None) -> _T:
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
            value = load()
            # 上游库可能「静默失败」：构造成功但模型为空（ClearVoice 缺权重时就是这样）。
            # verify 不通过就当作本地失败，交给下面的兜底逻辑。
            if verify is not None:
                verify(value)
            return value
    except Exception as exc:  # noqa: BLE001 — 本地缺/残/坏 → 兜底下载
        local_err = repr(exc)
        logger.warning("本地载入失败,兜底下载后重载 %s: %s", desc, local_err, extra={'layer': "ENGINES", 'component': "ModelFetch"})
    # 兜底必须在 except 块**之外**:异常 traceback 引用失败那次的栈帧,帧里可能是已上卡的半成品
    # (如扩散管线先 .to(cuda) 再挂 LoRA 失败)——块内兜底会带着这块显存重载而 OOM。出块即释放,再回收。
    reclaim_memory()
    try:
        if fetch is not None:
            fetch()
        value = load()
        if verify is not None:
            verify(value)
        return value
    except Exception as fetch_exc:  # noqa: BLE001
        raise RuntimeError(
            f"{desc or '模型'} 载入失败:本地载入失败({local_err});"
            f"兜底下载后重载仍失败({fetch_exc!r})") from fetch_exc
