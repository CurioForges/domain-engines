"""YouTube 采集引擎 —— yt-dlp 一体化:取元数据 / 下视频 / 下封面。

移植自旧系统 ``src/common/youtube_ingest.py``,并把散落在旧封面步骤(s11_cover)里的
「缩略图 URL → 落盘 → 统一转 JPEG」收编进来。至此一个视频源要用到的三件事——
**元数据、视频文件、封面图**——只在这一个引擎里发生。

不依赖 Data API Key 即可抓公开视频;合并 bestvideo+bestaudio 需系统 PATH 有 ffmpeg。
形态是纯工具类(同簇 FfmpegTools),非 BaseModel:无权重/无 GPU、三种操作而非单一
推理;进度经可选 ``progress(frac, msg)`` 回调上抛调用方(对齐 news_collect 惯例),
不往总线刷屏;分钟级的 ``download`` 打 start/finish 配对行(layer=ENGINES)。
"""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import tempfile
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import yt_dlp

from atelier_core.core import logger
from .ffmpeg_tools import FfmpegTools

_COMPONENT = "YouTubeIngest"
_LAYER = "ENGINES"

# 进度回调:frac ∈ [0,1] + 人读消息。与 news_collect 同型,由调用方转任务进度→前端。
ProgressCb = Callable[[float, str], None]
# 按需 cookie 刷新器(域注入):接 video_url,返回新鲜 Netscape cookie 文本。仅在下载走到
# 登录兜底级时才被引擎调用——引擎只依赖这个 Callable,不 import 任何域,保持纯净可移植
# (与 ProgressCb 同模式:cookie 的实际获取归 platform_adapters 域,引擎只认回调)。
CookieRefresher = Callable[[str], str]


@dataclass(frozen=True)
class IngestConfig:
    """引擎的**已解析**采集配置——引擎唯一的入参形态(一个值对象顶掉一堆构造旋钮)。

    可移植性的关键:cookie/画质/pot 的**获取**是域(platform_adapters)的事,它读库、
    提 cookie、连边车,组装好这个对象喂进来;引擎只认这里的字段,不 import 任何域、
    不碰存储枢纽。空 ``IngestConfig()`` = 全走 yt-dlp 内置默认(引擎裸用也能跑)。
    """

    cookie_text: str | None = None                 # Netscape cookies 文本本体(库为真相源;引擎每次调用落瞬态临时文件喂 yt-dlp、用完即删)
    cookie_file: str | None = None                 # 或指向已有 cookies.txt 路径(裸用/兜底);cookie_text 优先
    cookies_from_browser: tuple[str, ...] | None = None  # 或直取浏览器(如 ("firefox",));三者按 text>file>browser 取
    merge_format: str | None = None                # 合流封装;空=mp4
    extractor_args: dict[str, Any] | None = None   # yt-dlp 提取器高级参数
    js_runtime_node: str | None = None             # node 可执行路径(YouTube 有时需 JS 运行时)
    remote_components: tuple[str, ...] | None = None
    pot_base_url: str | None = None                # bgutil POT 供给器 base_url;非空则注入 extractor_args
    cookie_refresher: "CookieRefresher | None" = None  # 域注入:登录兜底级按需刷 cookie(不做即 None)


# ── 采集目标:画质**上限 1440p**(不取 4K),区间内尽可能高。画质逻辑写死、不做配置。
#    **不设高度下限**——超宽/竖屏视频高度可 <1080 但分辨率很高(如 2560×1066),下限会误杀:
#    严格目标在所有策略上必然失败、白跑一整遍(含登录兜底)才降级,故只保留 ≤1440 上限。──
_MERGE_FORMAT = "mp4"
_FMT_TARGET = "bestvideo[height<=1440]+bestaudio/best[height<=1440]"  # 达标:≤1440 中最高(无下限,超宽/竖屏不误杀)
_FMT_BEST_EFFORT = "bestvideo[height<=1440]+bestaudio/best[height<=1440]/best"                    # 降级:无区间格式时取 ≤1440 最高(实在没有再绝对最高)

# 下载/提取策略阶梯:每级 =(匿名?, player_client)。按"可用性 × 成本"排序,命中即止;
# cookie 级(匿名?=False)在无 cookie 时自动跳过。
#
# player_client 是"减法"——钉了就只从这几个 client 取数据。所以升级=**广撒网**(列更多
# client 撑大格式池),绝不"钉一小撮"把默认那套(含实测下成 1080p 的 android_vr)反而缩窄。
# None=yt-dlp 版本策展的默认集(当前匿名 = android_vr+web_safari,免 POT、已验证直出 1080p)。
_STRATEGIES: tuple[tuple[bool, tuple[str, ...] | None], ...] = (
    (True,  None),                                              # 匿名·默认(最快,已验证 1080p)
    (True,  ("android_vr", "web_safari", "tv", "ios", "mweb")), # 匿名·广撒网(比默认更宽,多凑直链)
    (False, None),                                              # 登录·默认(解锁年龄限制/需登录内容)
)


def _strat_name(no_cookies: bool, pc: tuple[str, ...] | None) -> str:
    """策略的人读名(日志用),如「匿名·默认」「登录·web+tv+web_safari」。"""
    return f"{'匿名' if no_cookies else '登录'}·{'默认' if not pc else '+'.join(pc)}"


class _YtDlpLogger:
    """把 yt-dlp 输出路由到系统 logger,避免它直接写 stdout/stderr(可能已关闭)。"""

    def debug(self, msg: str) -> None:
        pass  # quiet 模式忽略 debug

    def warning(self, msg: str) -> None:
        if "[GetPOT]" in msg:
            return  # PO Token 提示是已知无害噪音
        if "Failed to download m3u8" in msg:
            return  # HLS 清单超时是已知无害噪音,yt-dlp 会回退 DASH
        logger.warning("yt-dlp: %s", msg, layer=_LAYER, component=_COMPONENT)

    def error(self, msg: str) -> None:
        logger.error("yt-dlp: %s", msg, layer=_LAYER, component=_COMPONENT)


def _log_ytdlp_cookie_troubleshoot(exc: BaseException) -> None:
    """已知 Cookie 相关错误时给出可操作的下一步提示。"""
    msg = str(exc).lower()
    if "dpapi" in msg or "failed to decrypt" in msg:
        logger.warning(
            "yt-dlp 无法解密 Chrome Cookie(Windows DPAPI)。常见原因:用管理员身份运行了"
            "终端/服务、或与登录 Chrome 的 Windows 用户不一致。请改用 cookie_file:导出 "
            "Netscape 格式 cookies.txt,或在与平时使用 Chrome 相同的非管理员终端里运行。"
            "详见 https://github.com/yt-dlp/yt-dlp/issues/10927",
            layer=_LAYER, component=_COMPONENT)
    elif "could not copy" in msg and "cookie" in msg:
        logger.warning(
            "yt-dlp 无法复制浏览器 Cookie 库(通常因 Chrome 正在运行占用文件)。"
            "请完全退出 Chrome 后重试,或改用 cookie_file。",
            layer=_LAYER, component=_COMPONENT)


def _log_ytdlp_format_troubleshoot(exc: BaseException) -> None:
    if "requested format is not available" not in str(exc).lower():
        return
    logger.warning(
        "yt-dlp 报告「没有可用格式」(可能源本身无 1080p,或策略阶梯全被拒):"
        "请检查 Cookie / JS 运行时(EJS) / PO Token;"
        "见 https://github.com/yt-dlp/yt-dlp/wiki/EJS 与 PO-Token-Guide。",
        layer=_LAYER, component=_COMPONENT)


def _pick_thumbnail_url(thumbnails: list[Any] | None) -> str | None:
    if not thumbnails:
        return None
    cands = [t for t in thumbnails if isinstance(t, dict) and t.get("url")]
    if not cands:
        return None
    cands.sort(key=lambda t: (t.get("width") or 0, t.get("height") or 0), reverse=True)
    return str(cands[0]["url"])


@dataclass
class YouTubeVideoMetadata:
    """从 yt-dlp ``extract_info`` 抽取的常用字段;完整原始信息见 ``raw``。

    业务侧必备四类(入库/展示直接用):视频 ID(``video_id``)、标题(``title``)、
    简介(``description``)、封面(``thumbnail_url``,最高可用缩略图 URL;别名 ``cover_url``)。
    """

    video_id: str
    title: str
    description: str = ""
    duration_sec: int | None = None
    channel: str | None = None
    channel_id: str | None = None
    uploader: str | None = None
    upload_date: str | None = None  # YYYYMMDD
    webpage_url: str | None = None
    view_count: int | None = None
    thumbnail_url: str | None = None
    categories: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    language: str | None = None  # 原视频语言代码(如 "en"),来自 yt-dlp 元数据
    series: str | None = None    # 所属系列/节目名(yt-dlp series);发布合集子级 subcollection,空=无
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def cover_url(self) -> str | None:
        """封面图 URL,与 ``thumbnail_url`` 相同。"""
        return self.thumbnail_url

    @classmethod
    def from_ytdlp(cls, info: dict[str, Any]) -> "YouTubeVideoMetadata":
        return cls(
            video_id=str(info.get("id") or ""),
            title=str(info.get("title") or ""),
            description=str(info.get("description") or ""),
            duration_sec=int(d) if (d := info.get("duration")) is not None else None,
            channel=info.get("channel") or info.get("uploader"),
            channel_id=info.get("channel_id"),
            uploader=info.get("uploader"),
            upload_date=info.get("upload_date"),
            webpage_url=info.get("webpage_url") or info.get("original_url"),
            view_count=int(v) if (v := info.get("view_count")) is not None else None,
            thumbnail_url=info.get("thumbnail") or _pick_thumbnail_url(info.get("thumbnails")),
            categories=list(info.get("categories") or []),
            tags=list(info.get("tags") or []),
            language=info.get("language") or None,
            series=info.get("series") or None,
            raw=dict(info),
        )


class YouTubeIngest:
    """视频采集三件套:``fetch_metadata`` / ``download``(视频) / ``download_cover``(封面),
    以及一次拿齐的 ``ingest``。

    画质:**上限 1440p**(不取 4K)、目标=≤1440p 中尽可能高(无高度下限,不做配置)。下载走两遍策略阶梯,
    尽最大可能拿到 ≤1440p 最高档,拿不到才降级取绝对最高可用;合并为 ``mp4``。始终 ``quiet`` / ``no_warnings`` 防刷屏。
    其余运行时配置(cookie/pot/node 等)收敛进一个
    :class:`IngestConfig` 由调用方(platform_adapters 域)解析后传入——引擎不读库、不碰
    存储枢纽、不 import 任何域,始终可裸取移植(层纪律 + 可移植性的充要条件)。
    """

    def __init__(self, config: IngestConfig | None = None, *,
                 component: str = _COMPONENT) -> None:
        self._cfg = config or IngestConfig()
        self._component = component

    # ---- yt-dlp 选项与进度 -------------------------------------------------

    @contextlib.contextmanager
    def _cookie_session(self, text: str | None = None):
        """把 cookie 文本落进 0600 临时文件供 yt-dlp,用完即删——磁盘无常驻 cookie 文件。

        text 显式给定(登录级按需刷来的新鲜 cookie)则用它,否则回退实例的 cookie_text;
        都没有则 yield None(由 _base_opts 回退到 cookie_file/browser)。本体真相源在库。"""
        text = text or self._cfg.cookie_text
        if not text:
            yield None
            return
        fd, path = tempfile.mkstemp(prefix="ytck_", suffix=".txt")
        try:
            os.write(fd, text.encode("utf-8"))
            os.close(fd)
            os.chmod(path, 0o600)
            yield path
        finally:
            with contextlib.suppress(Exception):
                os.unlink(path)

    def _base_opts(self, cookie_override: str | None = None, *,
                   no_cookies: bool = False,
                   player_client: tuple[str, ...] | None = None) -> dict[str, Any]:
        cfg = self._cfg
        opts: dict[str, Any] = {
            "quiet": True,
            "no_warnings": True,
            "retries": 10,
            "fragment_retries": 10,
            "socket_timeout": 30,
            "logger": _YtDlpLogger(),  # 防止 yt-dlp 直接写 stdout/stderr
            # 音轨语言优先原声:YouTube 自动配音的多音轨里 bestaudio 按码率打平后
            # 可能落到配音轨(实录:英文 Shorts 抓到韩语配音轨,整轨韩语进管线,
            # job ef98b1af)。"lang" 前置=language_preference 高者优先
            # (原声=10 > 未标记=-1 > 配音=-10);无配音轨的视频零副作用。
            "format_sort": ["lang"],
        }
        # cookie 取值优先级:cookie_text(物化的临时文件)> cookie_file > 浏览器直取;
        # no_cookies=匿名会话(策略阶梯主路径,不带账号态);cookie 会话是阶梯的兜底级
        if no_cookies:
            pass
        elif cookie_override:
            opts["cookiefile"] = cookie_override
        elif cfg.cookie_file:
            opts["cookiefile"] = str(Path(cfg.cookie_file).resolve())
        elif cfg.cookies_from_browser:
            opts["cookiesfrombrowser"] = tuple(cfg.cookies_from_browser)
        # bgutil POT 供给器:base_url 折进 extractor_args(yt-dlp 机制,归引擎侧翻译)
        extractor_args = dict(cfg.extractor_args or {})
        # player_client 由策略阶梯显式给定(None=yt-dlp 默认组合,不钉)。钉哪组是"最大化
        # 下载可用性"的旋钮之一:web 保底不 403 + tv/web_safari 补高画质,匿名默认组合免 POT。
        if player_client:
            extractor_args.setdefault("youtube", {})["player_client"] = list(player_client)
        if cfg.pot_base_url:
            extractor_args.setdefault("youtubepot-bgutilhttp", {})["base_url"] = [cfg.pot_base_url]
        if extractor_args:
            opts["extractor_args"] = extractor_args
        if cfg.js_runtime_node:
            opts["js_runtimes"] = {"node": {"path": cfg.js_runtime_node}}
        if cfg.remote_components:
            opts["remote_components"] = set(cfg.remote_components)
        return opts

    @staticmethod
    def _fmt_bytes(n: int) -> str:
        units = ["B", "KB", "MB", "GB", "TB"]
        v = float(max(0, n))
        idx = 0
        while v >= 1024.0 and idx < len(units) - 1:
            v /= 1024.0
            idx += 1
        return f"{v:.1f}{units[idx]}"

    @staticmethod
    def _fmt_speed(v: float | int | None) -> str:
        if v is None:
            return "?"
        return f"{YouTubeIngest._fmt_bytes(int(v))}/s"

    def _make_progress_hook(self, progress: ProgressCb | None,
                            progress_state: dict[str, Any], key: str) -> Any:
        """yt-dlp progress_hooks → ①`logger.progress` 临时进度行(SSE 实时、不落库,前端按
        key 原地刷)②可选 `progress(frac, msg)` 回调(给调用方接任务进度条)。

        每 0.5s 至多上抛一次(防刷屏)。同时把 info_dict 与产出文件名回填 progress_state。"""
        last = {"ts": 0.0}

        def _hook(d: dict[str, Any]) -> None:
            status = str(d.get("status") or "")
            info = d.get("info_dict") if isinstance(d.get("info_dict"), dict) else {}
            if info:
                progress_state["info_dict"] = info
            if status == "downloading":
                now = time.time()
                if now - last["ts"] < 0.5:
                    return
                last["ts"] = now
                downloaded = int(d.get("downloaded_bytes") or 0)
                total = int(d.get("total_bytes") or d.get("total_bytes_estimate") or 0)
                frac = (downloaded / total) if total > 0 else 0.0
                total_disp = self._fmt_bytes(total) if total > 0 else "?"
                msg = (f"下载中 {frac * 100:5.1f}% {self._fmt_bytes(downloaded)}/{total_disp} "
                       f"速度 {self._fmt_speed(d.get('speed'))}")
                logger.progress(msg, layer=_LAYER, component=self._component,
                                key=key, frac=min(frac, 0.999))
                if progress is not None:
                    with contextlib.suppress(Exception):
                        progress(min(frac, 0.999), msg)
            elif status == "finished":
                progress_state["finished_filename"] = str(d.get("filename") or "")

        return _hook

    @staticmethod
    def _probe_media_quality(path: Path) -> str:
        """用 ffprobe 读最终文件真实画质(分辨率/fps/vcodec/acodec),失败返回 unknown。"""
        try:
            r = subprocess.run(
                ["ffprobe", "-v", "quiet", "-print_format", "json",
                 "-show_streams", str(path)],
                capture_output=True, text=True, encoding="utf-8", errors="replace")
            if r.returncode != 0:
                return "unknown"
            streams = (json.loads(r.stdout or "{}").get("streams") or [])
            if not isinstance(streams, list):
                return "unknown"
            v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
            a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
            parts: list[str] = []
            if isinstance(v_stream, dict):
                w = int(v_stream.get("width") or 0)
                h = int(v_stream.get("height") or 0)
                fps = _parse_fps(str(v_stream.get("r_frame_rate") or "").strip())
                if w > 0 and h > 0:
                    parts.append(f"{w}x{h}")
                if isinstance(fps, float) and fps > 0:
                    parts.append(f"{int(round(fps))}fps")
                if vcodec := str(v_stream.get("codec_name") or "").strip():
                    parts.append(f"v={vcodec}")
            if isinstance(a_stream, dict):
                if acodec := str(a_stream.get("codec_name") or "").strip():
                    parts.append(f"a={acodec}")
            return " | ".join(parts) if parts else "unknown"
        except Exception:
            return "unknown"

    # ---- 三件套 -----------------------------------------------------------

    def _has_cookies(self) -> bool:
        # 登录兜底级可用的条件:静态 cookie 三选一,或域注入了按需刷新器(用时才刷)
        cfg = self._cfg
        return bool(cfg.cookie_text or cfg.cookie_file or cfg.cookies_from_browser
                    or cfg.cookie_refresher)

    def _iter_strategies(self):
        """产出适用的策略 (匿名?, player_client);无 cookie 能力时自动跳过登录级。"""
        for no_cookies, pc in _STRATEGIES:
            if not no_cookies and not self._has_cookies():
                continue
            yield no_cookies, pc

    def _run_session(self, no_cookies, player_client, extra, run, url):
        """在指定会话/参数下执行 run(opts);cookie 级临时物化 cookie 喂 yt-dlp、用完即删。

        登录兜底级(no_cookies=False)才是**按需刷 cookie** 的唯一时机:域注入了刷新器就
        此刻拿 url 刷一次(尽力,失败回退库中已有);匿名两级绝不碰 cookie/刷新。"""
        if no_cookies:
            return run({**self._base_opts(no_cookies=True, player_client=player_client), **extra})
        fresh: str | None = None
        if self._cfg.cookie_refresher is not None:
            logger.info("走登录兜底级 → 按需刷新 cookie url=%s", url,
                        layer=_LAYER, component=self._component)
            try:
                fresh = self._cfg.cookie_refresher(url) or None
            except Exception as exc:  # noqa: BLE001
                logger.warning("按需刷新 cookie 失败,沿用库中已有 err=%s", exc,
                               layer=_LAYER, component=self._component)
        with self._cookie_session(fresh) as ck:
            return run({**self._base_opts(cookie_override=ck, player_client=player_client), **extra})

    def fetch_metadata(self, url: str) -> YouTubeVideoMetadata:
        """仅拉元数据,不下载音视频。返回常用字段见 :class:`YouTubeVideoMetadata`(详尽键见 ``raw``)。

        走与下载同一套策略阶梯(匿名默认 → 匿名广撒网 → 登录默认),逐级试到提取成功。"""
        logger.debug("yt-dlp extract_info url=%s", url, layer=_LAYER, component=self._component)

        def _extract(opts: dict[str, Any]) -> Any:
            with yt_dlp.YoutubeDL(opts) as ydl:  # type: ignore[arg-type]
                return ydl.extract_info(url, download=False)

        last_exc: Exception | None = None
        for no_cookies, pc in self._iter_strategies():
            try:
                info = self._run_session(no_cookies, pc, {"skip_download": True}, _extract, url)
                if isinstance(info, dict):
                    return YouTubeVideoMetadata.from_ytdlp(info)
                last_exc = RuntimeError("yt-dlp returned non-dict info")
            except Exception as exc:
                last_exc = exc
                logger.info("提取策略未命中 [%s] err=%s", _strat_name(no_cookies, pc), exc,
                            layer=_LAYER, component=self._component)
        if last_exc is not None:
            _log_ytdlp_cookie_troubleshoot(last_exc)
            _log_ytdlp_format_troubleshoot(last_exc)
            raise last_exc
        raise RuntimeError("yt-dlp 提取失败:无可用策略")

    def download(
        self,
        url: str,
        output_path: Path,
        *,
        merge_format: str | None = None,
        progress: ProgressCb | None = None,
    ) -> Path:
        """下载视频到指定路径(含扩展名,如 ``out/video.mp4``)。

        目标:≤1440p 中尽可能高(只设上限、无高度下限——超宽/竖屏高度可 <1080 但分辨率高)。两遍策略阶梯——第一遍
        逐级要 ≤1440p 的最高档(命中即止),全灭再放宽一遍取绝对最高可用(降级)。
        分钟级操作,打 start/finish 配对行。
        """
        mf = (merge_format if merge_format is not None else self._cfg.merge_format) or _MERGE_FORMAT
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        stem_pattern = str(out.with_suffix(""))
        progress_state: dict[str, Any] = {}
        prog_key = out.name           # 临时进度行的稳定 key(前端按它原地刷新);= video_id.mp4
        t0 = time.time()
        logger.info("yt-dlp 开始下载 %s 目标=≤1440p 最高", out.name,
                    layer=_LAYER, component=self._component, phase="start")

        def _dl_for(fs: str):
            def _run(opts: dict[str, Any]) -> None:
                opts = {**opts, "outtmpl": {"default": stem_pattern + ".%(ext)s"},
                        "format": fs, "merge_output_format": mf,
                        "progress_hooks": [
                            self._make_progress_hook(progress, progress_state, prog_key)]}
                with yt_dlp.YoutubeDL(opts) as ydl:  # type: ignore[arg-type]
                    ydl.download([url])
            return _run

        last_exc: Exception | None = None
        try:
            # 第一遍逐策略要 ≤1440p 最高档;全灭再第二遍放宽降级取绝对最高可用(有总比没有)
            for fs, strict in ((_FMT_TARGET, True), (_FMT_BEST_EFFORT, False)):
                for no_cookies, pc in self._iter_strategies():
                    try:
                        self._run_session(no_cookies, pc, {}, _dl_for(fs), url)
                    except Exception as exc:
                        last_exc = exc
                        logger.info("下载策略未命中 [%s%s] err=%s", _strat_name(no_cookies, pc),
                                    "" if strict else "·降级", exc,
                                    layer=_LAYER, component=self._component)
                        continue
                    resolved = self._resolve_output(out)
                    quality = self._probe_media_quality(resolved)
                    size_disp = self._fmt_bytes(resolved.stat().st_size) if resolved.exists() else "?"
                    if not strict:
                        logger.warning("未取到 ≤1440p 可合并格式,降级取绝对最高可用 file=%s quality=%s",
                                       resolved.name, quality,
                                       layer=_LAYER, component=self._component)
                    logger.info("yt-dlp 下载完成 file=%s size=%s quality=%s 策略=%s 耗时=%.1fs",
                                resolved.name, size_disp, quality, _strat_name(no_cookies, pc),
                                time.time() - t0,
                                layer=_LAYER, component=self._component, phase="finish")
                    return resolved
            if last_exc is not None:
                _log_ytdlp_cookie_troubleshoot(last_exc)
                _log_ytdlp_format_troubleshoot(last_exc)
                raise last_exc
            raise RuntimeError("yt-dlp 下载失败:无可用策略")
        finally:
            # 无论成败,清掉前端那条 live 进度行(黑匣子只留 start/finish 两条持久行)
            logger.progress("", layer=_LAYER, component=self._component, key=prog_key, done=True)

    @staticmethod
    def _resolve_output(out: Path) -> Path:
        """定位 yt-dlp 实际写出的文件(合并后扩展名可能与 out 不同)。"""
        if out.exists():
            return out.resolve()
        same_stem = sorted(out.parent.glob(out.stem + ".*"),
                           key=lambda p: p.stat().st_mtime, reverse=True)
        if same_stem:
            return same_stem[0].resolve()
        raise FileNotFoundError(f"No output file written for stem {out.stem} under {out.parent}")

    def download_cover(
        self,
        thumbnail_url: str,
        output_path: Path,
        *,
        retries: int = 3,
        timeout: float = 20.0,
    ) -> Path | None:
        """下载缩略图 → 统一转标准 JPEG 落盘。收编自旧封面步骤(s11_cover)散落逻辑。

        限时 + 重试:网络抖动(如 Errno 110 超时)值得多试几次,否则整个封面本地化会被跳过、
        该任务永远用截帧当封面,代价太大。全部失败返回 ``None``(非静默:每次失败都告警),
        由调用方决定截帧兜底——本引擎只负责「URL → 封面图」这一件事。
        """
        if not thumbnail_url:
            return None
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        raw = out.with_suffix(".raw")
        for attempt in range(1, retries + 1):
            try:
                with urllib.request.urlopen(thumbnail_url, timeout=timeout) as resp:
                    raw.write_bytes(resp.read())
                FfmpegTools.convert_image(raw, out)  # 统一转真实 JPEG(webp/avif→jpg)
                with contextlib.suppress(Exception):
                    raw.unlink()
                logger.info("封面下载完成 file=%s (第%d次)", out.name, attempt,
                            layer=_LAYER, component=self._component)
                return out
            except Exception as exc:
                if attempt < retries:
                    logger.warning("缩略图下载失败(第%d/%d次),%ds 后重试 err=%s",
                                   attempt, retries, 3 * attempt, exc,
                                   layer=_LAYER, component=self._component)
                    time.sleep(3 * attempt)
                else:
                    logger.warning("缩略图下载失败(已试%d次),交调用方截帧兜底 err=%s",
                                   retries, exc, layer=_LAYER, component=self._component)
        with contextlib.suppress(Exception):
            raw.unlink()
        return None

    def ingest(
        self,
        url: str,
        out_dir: Path,
        *,
        video_stem: str | None = None,
        cover_stem: str = "cover",
        merge_format: str | None = None,
        progress: ProgressCb | None = None,
    ) -> tuple[YouTubeVideoMetadata, Path, Path | None]:
        """一体化采集:取元数据 → 下视频(目标 1080p)→ 下封面,一次拿齐三件套。

        封面失败不致命(``cover_path=None``,调用方可截帧兜底)。
        Returns: ``(meta, video_path, cover_path | None)``。
        """
        out_dir = Path(out_dir)
        meta = self.fetch_metadata(url)
        stem = video_stem or meta.video_id or "video"
        video_path = self.download(
            url, out_dir / f"{stem}.mp4", merge_format=merge_format, progress=progress)
        cover_path = (self.download_cover(meta.thumbnail_url, out_dir / f"{cover_stem}.jpg")
                      if meta.thumbnail_url else None)
        return meta, video_path, cover_path


def _parse_fps(fps_raw: str) -> float | None:
    """把 yt-dlp/ffprobe 的 ``num/den`` 或纯数字帧率字符串解析成 float。"""
    if not fps_raw:
        return None
    try:
        if "/" in fps_raw:
            num, den = fps_raw.split("/", 1)
            den_f = float(den)
            return float(num) / den_f if den_f > 0 else None
        return float(fps_raw)
    except Exception:
        return None
