"""Pure ingest configuration; no execution libraries."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Callable
CookieRefresher = Callable[[str], str]

@dataclass(frozen=True)
class IngestConfig:
    """引擎的**已解析**采集配置——引擎唯一的入参形态(一个值对象顶掉一堆构造旋钮)。

    可移植性的关键:cookie/画质/pot 的**获取**是调用方的事(daemons 采集时经
    `publishers.ingest_session` 取得已确认有效的浏览器会话引用),组装好这个对象喂进来;
    引擎只认这里的字段,不 import 任何域、不碰存储。空 ``IngestConfig()`` = 全走 yt-dlp 内置默认。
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
