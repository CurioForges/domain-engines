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

from ... import logger
from .ffmpeg_tools import FfmpegTools

_COMPONENT = "YouTubeIngest"
_LAYER = "ENGINES"

# 进度回调:frac ∈ [0,1] + 人读消息。与 news_collect 同型,由调用方转任务进度→前端。
ProgressCb = Callable[[float, str], None]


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
    format_spec: str | None = None                 # yt-dlp 画质表达式;空=bestvideo*+bestaudio/best
    merge_format: str | None = None                # 合流封装;空=mp4
    extractor_args: dict[str, Any] | None = None   # yt-dlp 提取器高级参数
    js_runtime_node: str | None = None             # node 可执行路径(YouTube 有时需 JS 运行时)
    remote_components: tuple[str, ...] | None = None
    pot_base_url: str | None = None                # bgutil POT 供给器 base_url;非空则注入 extractor_args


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
        "yt-dlp 报告「没有可用格式」:请检查 Cookie / JS 运行时(EJS) / PO Token;"
        "见 https://github.com/yt-dlp/yt-dlp/wiki/EJS 与 PO-Token-Guide;"
        "可显式设置 format_spec、extractor_args 调优。",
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
            raw=dict(info),
        )


class YouTubeIngest:
    """视频采集三件套:``fetch_metadata`` / ``download``(视频) / ``download_cover``(封面),
    以及一次拿齐的 ``ingest``。

    默认注入高质量下载策略 ``bestvideo*+bestaudio/best`` 并优先合并为 ``mp4``;仅在显式
    配置 ``format_spec`` / ``merge_format`` 时覆盖。始终 ``quiet`` / ``no_warnings`` 防刷屏
    (不改格式与合并策略)。全部运行时配置(cookie/画质/pot 等)收敛进一个
    :class:`IngestConfig` 由调用方(platform_adapters 域)解析后传入——引擎不读库、不碰
    存储枢纽、不 import 任何域,始终可裸取移植(层纪律 + 可移植性的充要条件)。
    """

    def __init__(self, config: IngestConfig | None = None, *,
                 component: str = _COMPONENT) -> None:
        self._cfg = config or IngestConfig()
        self._component = component

    # ---- yt-dlp 选项与进度 -------------------------------------------------

    @contextlib.contextmanager
    def _cookie_session(self):
        """把 cookie_text 落进 0600 临时文件供 yt-dlp,用完即删——磁盘无常驻 cookie 文件。

        yield 一个 cookiefile 路径(cookie_text 存在时的临时文件;否则 None,由 _base_opts
        回退到 cookie_file/browser)。cookie 本体真相源在库,这里只是喂 CLI 的瞬态物化。"""
        if not self._cfg.cookie_text:
            yield None
            return
        fd, path = tempfile.mkstemp(prefix="ytck_", suffix=".txt")
        try:
            os.write(fd, self._cfg.cookie_text.encode("utf-8"))
            os.close(fd)
            os.chmod(path, 0o600)
            yield path
        finally:
            with contextlib.suppress(Exception):
                os.unlink(path)

    def _base_opts(self, cookie_override: str | None = None, *,
                   no_cookies: bool = False) -> dict[str, Any]:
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
        # no_cookies=匿名会话(SABR-only 账号实验回退:登录态全 client 无直链,匿名反而全格式)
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
        # player_client 钉子只用于**登录态**:多路并列(web 保底不 403 + tv/web_safari 补
        # 高画质)是为登录会话的 SABR/403 行为调的(三组对照坐实)。**匿名会话不钉**——
        # 让 yt-dlp 用它随版本策展的默认组合(实测 2026-07-17:匿名+默认=全格式含 4K,
        # 匿名+钉子反而报 DRM)。调用方可经 extractor_args 覆盖。
        if not no_cookies:
            extractor_args.setdefault("youtube", {}).setdefault(
                "player_client", ["web", "tv", "web_safari"])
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
                            progress_state: dict[str, Any]) -> Any:
        """yt-dlp progress_hooks → 可选 progress(frac, msg) 回调。

        每 0.5s 至多上抛一次(防回调风暴);无回调则纯静默(不往总线刷屏,进度显示是
        调用方/前端的事)。同时把 info_dict 与产出文件名回填 progress_state 供下载后取用。
        """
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
                if progress is None:
                    return
                downloaded = int(d.get("downloaded_bytes") or 0)
                total = int(d.get("total_bytes") or d.get("total_bytes_estimate") or 0)
                frac = (downloaded / total) if total > 0 else 0.0
                total_disp = self._fmt_bytes(total) if total > 0 else "?"
                msg = (f"下载中 {frac * 100:5.1f}% {self._fmt_bytes(downloaded)}/{total_disp} "
                       f"速度 {self._fmt_speed(d.get('speed'))}")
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

    @staticmethod
    def _is_sabr_lockout(exc: Exception) -> bool:
        """登录态被 SABR-only 实验封锁的症状:全部格式无直链 → 格式选择器空手而归。"""
        return "Requested format is not available" in str(exc)

    @staticmethod
    def _is_forbidden(exc: Exception) -> bool:
        """媒体直链被 CDN 拒(HTTP 403 Forbidden):格式已解析、拉流阶段才被拒(故非 SABR)。
        登录态/POT 绑定的 googlevideo 直链失效,匿名会话另拿一套直链常可绕过。"""
        s = str(exc)
        return "HTTP Error 403" in s or "403: Forbidden" in s

    @classmethod
    def _should_retry_anon(cls, exc: Exception) -> bool:
        """登录态失败可用匿名会话重试的两类症状:SABR 封锁(无直链)或 403(直链被拒)。"""
        return cls._is_sabr_lockout(exc) or cls._is_forbidden(exc)

    def _has_cookies(self) -> bool:
        cfg = self._cfg
        return bool(cfg.cookie_text or cfg.cookie_file or cfg.cookies_from_browser)

    def fetch_metadata(self, url: str) -> YouTubeVideoMetadata:
        """仅拉元数据,不下载音视频。返回常用字段见 :class:`YouTubeVideoMetadata`(详尽键见 ``raw``)。

        登录态撞 SABR-only 实验(格式全无直链)时自动回退匿名会话重试——实测(2026-07-17):
        账号被圈进实验后带 cookie 全 client 0 可下格式,匿名反而全格式(含 4K)。"""
        logger.debug("yt-dlp extract_info url=%s", url, layer=_LAYER, component=self._component)
        try:
            with self._cookie_session() as ck:
                opts = {**self._base_opts(cookie_override=ck), "skip_download": True}
                with yt_dlp.YoutubeDL(opts) as ydl:  # type: ignore[arg-type]
                    info = ydl.extract_info(url, download=False)
        except Exception as exc:
            if self._should_retry_anon(exc) and self._has_cookies():
                logger.warning("登录态提取失败(SABR 封锁或直链 403),回退匿名会话重试 url=%s",
                               url, layer=_LAYER, component=self._component)
                opts = {**self._base_opts(no_cookies=True), "skip_download": True}
                with yt_dlp.YoutubeDL(opts) as ydl:  # type: ignore[arg-type]
                    info = ydl.extract_info(url, download=False)
            else:
                _log_ytdlp_cookie_troubleshoot(exc)
                _log_ytdlp_format_troubleshoot(exc)
                raise
        if not isinstance(info, dict):
            raise RuntimeError("yt-dlp returned non-dict info")
        return YouTubeVideoMetadata.from_ytdlp(info)

    def download(
        self,
        url: str,
        output_path: Path,
        *,
        format_spec: str | None = None,
        merge_format: str | None = None,
        info_dict: dict[str, Any] | None = None,
        progress: ProgressCb | None = None,
    ) -> Path:
        """下载视频到指定路径(含扩展名,如 ``out/video.mp4``)。

        format_spec/merge_format 非空则覆盖实例值;均空则用内置默认(bestvideo*+bestaudio,mp4)。
        info_dict 由 ``fetch_metadata().raw`` 提供时跳过 yt-dlp 内部 extract_info,
        避免重复解析 m3u8/DASH 的超时延迟。分钟级操作,打 start/finish 配对行。
        """
        fs = (format_spec if format_spec is not None else self._cfg.format_spec) or "bestvideo*+bestaudio/best"
        mf = (merge_format if merge_format is not None else self._cfg.merge_format) or "mp4"
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        stem_pattern = str(out.with_suffix(""))
        progress_state: dict[str, Any] = {}
        t0 = time.time()
        logger.info("yt-dlp 开始下载 %s format=%s", out.name, fs,
                    layer=_LAYER, component=self._component, phase="start")
        def _dl(base: dict[str, Any]) -> None:
            opts: dict[str, Any] = {
                **base,
                "outtmpl": {"default": stem_pattern + ".%(ext)s"},
                "format": fs,
                "merge_output_format": mf,
                "progress_hooks": [self._make_progress_hook(progress, progress_state)],
            }
            with yt_dlp.YoutubeDL(opts) as ydl:  # type: ignore[arg-type]
                if info_dict is not None:
                    ydl.process_ie_result(dict(info_dict), download=True)
                else:
                    ydl.download([url])

        try:
            with self._cookie_session() as ck:
                _dl(self._base_opts(cookie_override=ck))
        except Exception as exc:
            if self._should_retry_anon(exc) and self._has_cookies():
                # 登录态被 SABR 封锁 或 直链拉流 403 → 匿名会话重下(实测匿名反而全格式含 4K)。
                # info_dict 来自登录态提取,其格式可能无直链/已失效,匿名重试须重新提取 → 置 None。
                logger.warning("登录态下载失败(SABR 封锁或直链 403),匿名会话重下 url=%s err=%s",
                               url, exc, layer=_LAYER, component=self._component)
                info_dict = None
                _dl(self._base_opts(no_cookies=True))
            else:
                _log_ytdlp_cookie_troubleshoot(exc)
                _log_ytdlp_format_troubleshoot(exc)
                raise
        resolved = self._resolve_output(out)
        quality = self._probe_media_quality(resolved)
        size_disp = self._fmt_bytes(resolved.stat().st_size) if resolved.exists() else "?"
        logger.info("yt-dlp 下载完成 file=%s size=%s quality=%s 耗时=%.1fs",
                    resolved.name, size_disp, quality, time.time() - t0,
                    layer=_LAYER, component=self._component, phase="finish")
        return resolved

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
        format_spec: str | None = None,
        merge_format: str | None = None,
        progress: ProgressCb | None = None,
    ) -> tuple[YouTubeVideoMetadata, Path, Path | None]:
        """一体化采集:取元数据 → 下视频 → 下封面,一次拿齐三件套。

        复用 ``fetch_metadata`` 的 info_dict 传给 ``download``,避免 yt-dlp 重复 extract_info。
        封面失败不致命(``cover_path=None``,调用方可截帧兜底)。
        Returns: ``(meta, video_path, cover_path | None)``。
        """
        out_dir = Path(out_dir)
        meta = self.fetch_metadata(url)
        stem = video_stem or meta.video_id or "video"
        video_path = self.download(
            url, out_dir / f"{stem}.mp4",
            format_spec=format_spec, merge_format=merge_format,
            info_dict=meta.raw, progress=progress)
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
