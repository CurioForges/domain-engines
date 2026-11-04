"""NewsCollectEngine:资讯采集引擎(news_digest N01)——全品类"最热+最新",打破信息茧房。
(自 src/engines/news_collect_engine.py 移植:采集/过滤/聚类/评分逐行一致;
 配置改注入、落库归调用方(daemons 资讯采集服务)——引擎归纯。)

三腿采集(config.toml [news_digest],端点均经 2026-07-04 实测):
  ① 热榜聚合(热度真值):百度热搜 / 头条热榜 / B站热门——自带全品类热度排名;
  ② RSS 多品类常规源(结构化稳定);
  ③ SearXNG 反查富化:对热度前 N 条用标题反查,补摘要/跨源验证/配图。

流水:采集 → 合规粗滤(banned_keywords,宁严勿松;精判在选题层 LLM 合规门)→
时效过滤 → 三层去重(本轮 URL / news_items 库内 / 跨源同题聚类,聚类计数即热度信号)→
热度评分 → 落库 → 按热度倒序返回。

热度分 = 热榜排名分(主,榜单位次越靠前越高)+ 跨源数×8 + 时效衰减(48h 线性)。

条目 schema(对齐 DirectorEngine.items):
  {title, summary, source, url, image, published_at, channel, heat, hot_rank, cluster_size}
"""

from __future__ import annotations

import asyncio
import hashlib
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable
from urllib.parse import quote, urlsplit, urlunsplit

from domains.engines.llm.llm_base import ollama_host
from atelier_runtime import logger
from domains.engines.base import BaseModel

_TITLE_SIM = 0.6   # 跨源同题聚类阈值(difflib 兜底用,字符相似)
# 向量模型名归 EmbeddingEngine._MODEL_NAME(单一真源);此处不再重复常量
_EMB_SIM = 0.60    # 向量余弦同事件阈值(标定:同事件改写≥0.65,不同话题≤0.44,0.60 居中安全)
_UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}


def _cfg(sources: dict[str, Any] | None = None) -> dict[str, Any]:
    """采集源配置:调用方注入(运行时配置=调用方域的数据,daemons 采集服务传入),
    键与默认值同旧版 config.toml [news_digest] 读取逻辑。"""
    c = sources or {}
    return {
        "searxng_url": str(c.get("searxng_url") or "").rstrip("/"),
        "engines": [str(x) for x in (c.get("searxng_engines") or [])],
        "hotlists": [str(x) for x in (c.get("hotlists") or [])],
        "rss_feeds": [str(x) for x in (c.get("rss_feeds") or [])],
        "rss_feeds_intl": [str(x) for x in (c.get("rss_feeds_intl") or [])],
        "enrich_top": int(c.get("enrich_top") or 12),
        "max_age_hours": int(c.get("max_age_hours") or 48),
        "per_query_limit": int(c.get("per_query_limit") or 20),
        "banned": [str(x) for x in (c.get("banned_keywords") or [])],
        "curate": bool(c.get("curate", True)),   # False=只采不筛(聚类/富化留给任务执行)
        # 显式空 = 不用向量(_embed 文档语义;or-回退会把显式空顶回默认,背离声明)
        "ollama_host": str(ollama_host() if c.get("ollama_host") is None
                           else c["ollama_host"]).rstrip("/"),
        "embedding_model": str(c.get("embedding_model") or ""),
    }


def _norm_url(url: str) -> str:
    try:
        sp = urlsplit(url.strip())
        return urlunsplit((sp.scheme.lower(), sp.netloc.lower(), sp.path, sp.query, ""))
    except Exception:  # noqa: BLE001
        return url.strip()


def _url_hash(url: str) -> str:
    return hashlib.md5(_norm_url(url).encode("utf-8")).hexdigest()


def _is_aggregator_url(u: str) -> bool:
    """搜索/热榜聚合页(非真实文章):百度搜索、头条 trending、bing/sogou/360 搜索等。"""
    return any(p in u for p in ("baidu.com/s?", "/s?wd=", "toutiao.com/trending",
                                "toutiao.com/hot", "bing.com/search", "sogou.com/web",
                                "so.com/s", "quark.cn"))


def _parse_dt(raw: Any) -> datetime | None:
    s = str(raw or "").strip()
    if not s:
        return None
    dt = None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        try:
            dt = parsedate_to_datetime(s)
        except Exception:  # noqa: BLE001
            return None
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def _http_client(**kw: Any) -> "Any":
    """httpx.Client 工厂:**强制 IPv4**。

    WSL2 下 IPv6 是黑洞而 httpx 无 happy-eyeballs——AAAA 记录逐个挂满 connect 超时才轮到
    IPv4(实测 B站 60s/头条 12s/SearXNG 11s;curl 因并行 v4/v6 仅 0.3s)。绑定 IPv4 本地
    地址后只走 A 记录,恢复到 curl 级延迟(B站 0.16s)。
    """
    import httpx
    return httpx.Client(transport=httpx.HTTPTransport(local_address="0.0.0.0"), **kw)


_YEAR_MARK_RE = re.compile(r"\((\d{4})\)")


def _content_marked_old(title: str, now_year: int) -> bool:
    """标题含 (YYYY) 且为往年 → 内容是旧料。

    HN 等聚合器惯例在标题尾部标注被链接内容的原始年份(如 "…bounty (2025)");
    这类旧内容会被"新鲜的提交时间"顶上榜、绕过发表日期时效门,溜进当日简报。
    只认括号内 4 位年份(避免误伤 "America 250" 这类非年份数字)。
    """
    for m in _YEAR_MARK_RE.findall(title or ""):
        if 1900 <= int(m) < now_year:
            return True
    return False


class NewsCollectEngine(BaseModel):
    """全品类热点采集:热榜 + RSS + SearXNG 富化 → 合规滤 → 去重 → 热度分 → 落库返回。
    
    继承 BaseModel:复用统一生命周期日志(开始+收口两行,无心跳);阶段进度经
    progress 回调上抛调用方(任务进度→前端)。纯网络无权重,_load_impl 仅置标记。
    
    接口地址：engines.NewsCollectEngine
    
    输入（data 为 JSON 对象）：
      init：构造参数对象，可省略。
      kwargs：推理参数对象，按下方参数填写。
      args：位置参数数组，可省略；与 kwargs 对应同一套推理参数，不重复填写。
    
    构造参数（data.init）：
      无额外参数。
    
    推理参数（data.kwargs）：
      sources：dict[str, Any] | None；可省略，默认 None。
      progress：Callable[[float, str], None] | None；可省略，默认 None。
      可接收额外关键字参数，具体行为见本引擎说明。
    
    参数与结果说明：
    采集一轮:返回 {"clustered": [...按热度倒序...], "stats": 部分统计}。
    
    与旧版的层次差异(语义不变,见 task/collect_service.py):落库与候选池读取
    上交给采集服务——引擎归纯(零持久化),对外行为由服务包装后与旧版一致。
    
    进度呈现只走 progress(frac, msg) 回调上抛调用方(任务进度→前端);
    _infer_progress_hint 仅作最近阶段标记(排障看引擎状态用,不打印)。
    
    返回值：
      dict[str, Any]
      普通值直接返回；图像、数组和张量返回引擎域文件引用，可传给后续引擎还原。
    
    执行约定：
      本域内串行完成加载、推理和资源释放；失败返回 execution_failed。
      call_id 可选，用于业务调用去重与取消；不传时采用内核 message_id。
      job_id、attempt、step 为可选审计字段。模型依赖与权重在实际调用时检查。
    """

    ENV = 'hf4-media'

    _RECLAIM_AFTER_INFER = False   # 纯网络/文本,无显存或大缓冲

    def __init__(self) -> None:
        super().__init__()
        self.device = "cpu"   # 纯网络引擎:跳过 GPU 探测(非语义优化;原版探测结果亦未使用)

    def _load_impl(self, device_id: str | None = None) -> None:
        self.model = "news_collect"          # 基类要求 _load_impl 写 self.model(无实义权重)
        self._model_source = "network-multisource"

    # ── 腿①:热榜聚合(每榜一个解析器;单榜失败不影响其它)────────────────────────
    @staticmethod
    def _fetch_hotlists(client: Any, boards: list[str], limit: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []

        def _baidu() -> None:
            d = client.get("https://top.baidu.com/api/board?tab=realtime", timeout=12,
                           headers={**_UA, "Referer": "https://top.baidu.com/board?tab=realtime"}).json()
            rows: list = []
            for card in (d.get("data") or {}).get("cards") or []:
                rows += (card.get("topContent") or []) + (card.get("content") or [])
            rows = [r for r in rows if str(r.get("word") or "").strip()]
            for rk, r in enumerate(rows[:limit], 1):
                out.append({"title": str(r.get("word") or "").strip(),
                            "summary": str(r.get("desc") or "").strip()[:400],
                            "url": str(r.get("url") or r.get("rawUrl") or "").strip(),
                            "image": str(r.get("img") or "").strip(),
                            "source": "百度热搜", "channel": "hotlist:baidu", "intl": False,
                            "hot_rank": rk, "published_at": None})

        def _toutiao() -> None:
            d = client.get("https://www.toutiao.com/hot-event/hot-board/?origin=toutiao_pc",
                           timeout=12).json()
            for rk, r in enumerate((d.get("data") or [])[:limit], 1):
                out.append({"title": str(r.get("Title") or "").strip(),
                            "summary": "",
                            "url": str(r.get("Url") or "").strip(),
                            "image": str(((r.get("Image") or {}).get("url")) or "").strip(),
                            "source": "头条热榜", "channel": "hotlist:toutiao", "intl": False,
                            "hot_rank": rk, "published_at": None})

        def _bilibili() -> None:
            d = client.get("https://api.bilibili.com/x/web-interface/popular?ps=%d" % min(limit, 50),
                           timeout=12).json()
            for rk, r in enumerate(((d.get("data") or {}).get("list") or [])[:limit], 1):
                out.append({"title": str(r.get("title") or "").strip(),
                            "summary": str(r.get("desc") or "").strip()[:400],
                            "url": str(r.get("short_link_v2") or
                                       f"https://www.bilibili.com/video/{r.get('bvid','')}").strip(),
                            "image": str(r.get("pic") or "").strip(),
                            "source": "B站热门", "channel": "hotlist:bilibili", "intl": False,
                            "hot_rank": rk,
                            "published_at": (datetime.utcfromtimestamp(r["pubdate"])
                                             if r.get("pubdate") else None)})

        def _hackernews() -> None:
            ids = client.get("https://hacker-news.firebaseio.com/v0/topstories.json",
                             timeout=12).json()[: min(limit, 15)]
            for rk, iid in enumerate(ids, 1):
                try:
                    r = client.get(f"https://hacker-news.firebaseio.com/v0/item/{iid}.json",
                                   timeout=10).json() or {}
                except Exception:  # noqa: BLE001
                    continue
                title = str(r.get("title") or "").strip()
                url = str(r.get("url") or f"https://news.ycombinator.com/item?id={iid}").strip()
                if not title:
                    continue
                out.append({"title": title, "summary": "",
                            "url": url, "image": "",
                            "source": "HackerNews", "channel": "hotlist:hackernews", "intl": True,
                            "hot_rank": rk,
                            "published_at": (datetime.utcfromtimestamp(r["time"])
                                             if r.get("time") else None)})

        for name, fn in (("baidu", _baidu), ("toutiao", _toutiao), ("bilibili", _bilibili),
                         ("hackernews", _hackernews)):
            if name not in boards:
                continue
            try:
                fn()
            except Exception as exc:  # noqa: BLE001
                logger.warning("NewsCollect: 热榜 %s 拉取失败 err=%s", name, exc,
                               layer="ENGINES", component="NewsCollectEngine")
        return out

    # ── 腿②:RSS(标准库解析)──────────────────────────────────────────────────
    @staticmethod
    def _fetch_rss(client: Any, feed_url: str, limit: int, intl: bool = False) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        try:
            resp = client.get(feed_url, timeout=15, follow_redirects=True)
            resp.raise_for_status()
            root = ET.fromstring(resp.content)
        except Exception as exc:  # noqa: BLE001
            logger.warning("NewsCollect: RSS 拉取失败 %s err=%s", feed_url, exc,
                           layer="ENGINES", component="NewsCollectEngine")
            return out
        ns = "{http://www.w3.org/2005/Atom}"
        site = urlsplit(feed_url).netloc
        nodes = list(root.iter("item")) or list(root.iter(f"{ns}entry"))
        for node in nodes[:limit]:
            def _t(tag: str) -> str:
                el = node.find(tag)
                return (el.text or "").strip() if el is not None and el.text else ""
            title = _t("title") or _t(f"{ns}title")
            link = _t("link")
            if not link:
                el = node.find(f"{ns}link")
                link = (el.get("href") or "").strip() if el is not None else ""
            if not (title and link):
                continue
            desc = re.sub(r"<[^>]+>", "", _t("description") or _t(f"{ns}summary")).strip()[:400]
            pub = _t("pubDate") or _t(f"{ns}updated") or _t(f"{ns}published")
            out.append({"title": title, "summary": desc, "url": link, "image": "",
                        "source": site, "channel": "rss", "hot_rank": None, "intl": intl,
                        "published_at": _parse_dt(pub)})
        return out

    # ── 腿③:SearXNG 反查富化(补摘要/配图/跨源计数)───────────────────────────
    @staticmethod
    def _enrich(client: Any, base: str, engines: list[str], item: dict[str, Any]) -> None:
        if not base:
            return
        q = item["title"][:40]
        url = f"{base}/search?q={quote(q)}&format=json&engines={quote(','.join(engines))}"
        try:
            data = client.get(url, timeout=25).json()
        except Exception:  # noqa: BLE001
            return
        import difflib
        hits = 0
        for r in data.get("results", [])[:10]:
            sim = difflib.SequenceMatcher(None, item["title"], str(r.get("title") or "")).ratio()
            if sim < 0.45:
                continue
            hits += 1
            r_url = str(r.get("url") or "").strip()
            # 热榜条目的 url 常是搜索/聚合页(非文章);强匹配到真实文章链接则升级为原文链接(供简介引用)
            if sim >= 0.6 and _is_aggregator_url(item.get("url", "")) and r_url and not _is_aggregator_url(r_url):
                item["url"] = r_url
            if not item.get("summary") and r.get("content"):
                item["summary"] = str(r["content"]).strip()[:400]
            if not item.get("image") and (r.get("thumbnail") or r.get("img_src")):
                item["image"] = str(r.get("thumbnail") or r.get("img_src")).strip()
            if not item.get("published_at") and r.get("publishedDate"):
                item["published_at"] = _parse_dt(r.get("publishedDate"))
        item["cluster_size"] = item.get("cluster_size", 1) + min(hits, 3)   # 封顶,防站内自匹配膨胀

    # ── 合规粗滤 ─────────────────────────────────────────────────────────────
    @staticmethod
    def _compliant(item: dict[str, Any], banned: list[str]) -> bool:
        text = f"{item.get('title','')} {item.get('summary','')}"
        return not any(b and b in text for b in banned)

    # ── 跨源同题聚类(合并计数 = 热度信号)─────────────────────────────────────
    @staticmethod
    def _merge_into(dup: dict[str, Any], it: dict[str, Any]) -> None:
        """把 it 并入 dup:计数+1,补齐更优的摘要/图/日期/榜位。"""
        dup["cluster_size"] = dup.get("cluster_size", 1) + 1
        if len(it.get("summary") or "") > len(dup.get("summary") or ""):
            dup["summary"] = it["summary"]
        if not dup.get("image") and it.get("image"):
            dup["image"] = it["image"]
        if not dup.get("published_at") and it.get("published_at"):
            dup["published_at"] = it["published_at"]
        if dup.get("hot_rank") is None and it.get("hot_rank") is not None:
            dup["hot_rank"] = it["hot_rank"]
            dup["source"] = it["source"]

    @staticmethod
    def _embed(titles: list[str], ollama_host: str = "", embedding_model: str = "") -> "Any":
        """批量向量化标题 → L2 归一化矩阵;失败返回 None(退回 difflib)。

        走 EmbeddingEngine(与 llm_base 同规范:ollama 客户端 + 内建重试 +
        keep_alive=0 卸载回收)——ollama 访问统一一条路,不再手写裸 httpx。"""
        if not titles or not ollama_host.strip():   # 空 host=显式不用向量,直接 difflib 兜底
            return None
        try:
            from domains.engines.llm.embedding import EmbeddingEngine
            with EmbeddingEngine(model=embedding_model or None, host=ollama_host) as emb:
                vecs = emb.infer(titles)
            return vecs if getattr(vecs, "size", 0) else None
        except Exception as exc:  # noqa: BLE001
            logger.warning("NewsCollect: 向量 embed 失败,退回字符相似聚类 err=%s", exc,
                           layer="ENGINES", component="NewsCollectEngine")
            return None

    @classmethod
    def _cluster(cls, items: list[dict[str, Any]], ollama_host: str = "",
                 embedding_model: str = "") -> list[dict[str, Any]]:
        """同题聚类:优先向量余弦(qwen3-embedding,语义级跨源合并),不可用时退回字符相似。"""
        for it in items:
            it.setdefault("cluster_size", 1)
        vecs = cls._embed([str(it.get("title") or "") for it in items], ollama_host,
                          embedding_model)
        if vecs is not None:
            import numpy as np
            kept: list[dict[str, Any]] = []
            kept_idx: list[int] = []
            for i, it in enumerate(items):
                dup = None
                for pos, ki in enumerate(kept_idx):
                    if float(vecs[i] @ vecs[ki]) >= _EMB_SIM:   # 已归一化,点积=余弦
                        dup = kept[pos]
                        break
                if dup is None:
                    kept.append(it)
                    kept_idx.append(i)
                else:
                    cls._merge_into(dup, it)
            return kept
        # 兜底:字符相似
        import difflib
        kept = []
        for it in items:
            dup = next((k for k in kept
                        if difflib.SequenceMatcher(None, it["title"], k["title"]).ratio() >= _TITLE_SIM), None)
            if dup is None:
                kept.append(it)
            else:
                cls._merge_into(dup, it)
        return kept

    # ── 热度评分 ─────────────────────────────────────────────────────────────
    _BOARD_WEIGHT = {"hotlist:baidu": 1.0, "hotlist:toutiao": 1.0, "hotlist:bilibili": 0.6,
                     "hotlist:hackernews": 0.9}

    @classmethod
    def _heat(cls, item: dict[str, Any], max_age_hours: int) -> float:
        score = 0.0
        rk = item.get("hot_rank")
        ch = str(item.get("channel") or "")
        if rk:                                   # 热榜位次:第1名 50 分,线性衰减;按榜属性加权(B站文娱降权)
            score += max(0.0, 50.0 - (rk - 1)) * cls._BOARD_WEIGHT.get(ch, 1.0)
        score += (item.get("cluster_size", 1) - 1) * 8.0   # 跨源重复度
        dt = item.get("published_at")
        if dt:                                   # 时效:48h 线性衰减,最多 20 分
            age_h = max(0.0, (datetime.utcnow() - dt).total_seconds() / 3600)
            score += max(0.0, 20.0 * (1 - age_h / max_age_hours))
        elif ch.startswith("hotlist:"):          # 热榜天然实时,无时间戳也给满时效分(榜间公平)
            score += 20.0
        return round(score, 1)

    # ── SearXNG 引擎探活(动态调用:候选池 → 本轮健康子集)─────────────────────
    @staticmethod
    def probe_engines(client: Any, base: str, candidates: list[str]) -> list[str]:
        """逐候选并发探一次(1 条小查询),返回真返回结果的健康子集(保候选序)。

        为何必须探而不是直接用:① 引擎会"静默死"(bing:HTTP 200 但 0 结果,
        实测长期如此);② SearXNG 对**未知引擎名整组回退默认混排**(engines=google
        未启用时返回 78 条默认引擎大杂烩)——静态清单一旦漂移,富化数据被污染。
        全挂时返回原候选(优雅降级,交由逐条富化自然空转)。"""
        if not base or not candidates:
            return list(candidates)
        from concurrent.futures import ThreadPoolExecutor

        def _ok(e: str) -> bool:
            try:
                r = client.get(f"{base}/search?q=news&format=json&engines={quote(e)}",
                               timeout=8)
                d = r.json()
                if any(e in str(u) for u in (d.get("unresponsive_engines") or [])):
                    return False
                return len(d.get("results") or []) > 0
            except Exception:  # noqa: BLE001
                return False

        with ThreadPoolExecutor(max_workers=min(8, len(candidates))) as pool:
            healthy = [e for e, ok in zip(candidates, pool.map(_ok, candidates)) if ok]
        if healthy:
            dropped = [e for e in candidates if e not in healthy]
            if dropped:
                logger.info("SearXNG 引擎探活:可用=%s 本轮剔除=%s",
                            healthy, dropped, layer="ENGINES",
                            component="NewsCollectEngine")
            return healthy
        logger.warning("SearXNG 引擎探活:候选全挂,按配置直用(富化可能空转)%s",
                       candidates, layer="ENGINES", component="NewsCollectEngine")
        return list(candidates)

    # ── 筛选级加工(任务执行时对候选池纯计算,不落库)────────────────────────────
    @classmethod
    def curate_pool(cls, items: list[dict[str, Any]], sources: dict[str, Any] | None = None,
                    progress: Callable[[float, str], None] | None = None
                    ) -> list[dict[str, Any]]:
        """同题聚类(跨源合并计数)→ 热度 → searxng 富化头部 → 重算热度,按热度倒序。

        采集(手动/逐源/任务现采)只入原始事实;本方法是唯一的筛选级加工入口,
        由日报任务执行时对**汇集后的池**调用(跨源语境才有聚类/富化的意义)。"""
        def _p(frac: float, msg: str) -> None:
            if progress is not None:
                try:
                    progress(frac, msg)
                except Exception:  # noqa: BLE001
                    pass

        cfg = _cfg(sources)
        for it in items:
            it.setdefault("cluster_size", 1)
        with _http_client(headers=_UA) as client:
            _p(0.05, f"同题聚类({len(items)} 条)…")
            clustered = cls._cluster(items, cfg["ollama_host"], cfg["embedding_model"])
            for it in clustered:
                it["heat"] = cls._heat(it, cfg["max_age_hours"])
            clustered.sort(key=lambda x: x["heat"], reverse=True)
            top = clustered[: cfg["enrich_top"]]
            # 动态调用:配置是候选池,本轮富化只用探活后的健康子集
            engines = (cls.probe_engines(client, cfg["searxng_url"], cfg["engines"])
                       if top and cfg["searxng_url"] else cfg["engines"])
            _p(0.30, f"聚类完成 {len(clustered)} 条,SearXNG 富化头部 {len(top)} 条…")
            for k, it in enumerate(top):
                cls._enrich(client, cfg["searxng_url"], engines, it)
                it["heat"] = cls._heat(it, cfg["max_age_hours"])
                _p(0.30 + 0.70 * (k + 1) / max(len(top), 1), f"富化 {k + 1}/{len(top)}")
        return clustered

    # ── 数据源诊断(前端诊断卡片用;逐源真实小抓取+计时,复用现有抓取腿)──────────────
    @classmethod
    def diagnose(cls, sources: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """逐个探测全部数据源:热榜各板 / RSS(国内+海外)/ SearXNG。
        返回 [{kind, name, url?, ok, latency_ms, items?, error?}, ...](顺序=配置序)。"""
        from concurrent.futures import ThreadPoolExecutor

        cfg = _cfg(sources)

        def _probe(kind: str, name: str, fn, url: str = "") -> dict[str, Any]:
            t0 = time.monotonic()
            try:
                n = fn()
                return {"kind": kind, "name": name, "url": url, "ok": n > 0,
                        "latency_ms": int((time.monotonic() - t0) * 1000), "items": n,
                        **({} if n > 0 else {"error": "返回 0 条(源变更/被拦?)"})}
            except Exception as exc:  # noqa: BLE001
                return {"kind": kind, "name": name, "url": url, "ok": False,
                        "latency_ms": int((time.monotonic() - t0) * 1000),
                        "error": str(exc)[:100]}

        _HOT_NAME = {"baidu": "百度热搜", "toutiao": "头条热榜", "bilibili": "B站热门", "hackernews": "HackerNews"}
        with _http_client(headers=_UA, timeout=10) as client:   # httpx.Client 线程安全,跨 worker 共享
            tasks: list[tuple[str, str, Any, str]] = []
            for b in cfg["hotlists"]:
                tasks.append(("hotlist", _HOT_NAME.get(b, b),
                              lambda b=b: len(cls._fetch_hotlists(client, [b], 5)), ""))
            for feed in cfg["rss_feeds"]:
                tasks.append(("rss", feed.split("//", 1)[-1][:48],
                              lambda f=feed: len(cls._fetch_rss(client, f, 5, intl=False)), feed))
            for feed in cfg["rss_feeds_intl"]:
                tasks.append(("rss_intl", feed.split("//", 1)[-1][:48],
                              lambda f=feed: len(cls._fetch_rss(client, f, 5, intl=True)), feed))
            if cfg["searxng_url"]:
                def _sx() -> int:
                    r = client.get(f"{cfg['searxng_url']}/search?q=%E6%B5%8B%E8%AF%95&format=json"
                                   f"&engines={quote(','.join(cfg['engines'][:2]))}", timeout=10)
                    return len(r.json().get("results", []))
                tasks.append(("searxng", "SearXNG 富化", _sx, cfg["searxng_url"]))
            # 并发探测(墙钟≈最慢单源);pool.map 保持配置序输出
            with ThreadPoolExecutor(max_workers=min(8, len(tasks) or 1)) as pool:
                return list(pool.map(lambda t: _probe(*t), tasks))

    # ── 推理入口 ──────────────────────────────────────────────────────────────
    def _infer_impl(self, sources: dict[str, Any] | None = None,
                    progress: Callable[[float, str], None] | None = None,
                    **_ignored: Any) -> dict[str, Any]:
        """采集一轮:返回 {"clustered": [...按热度倒序...], "stats": 部分统计}。

        与旧版的层次差异(语义不变,见 task/collect_service.py):落库与候选池读取
        上交给采集服务——引擎归纯(零持久化),对外行为由服务包装后与旧版一致。

        进度呈现只走 progress(frac, msg) 回调上抛调用方(任务进度→前端);
        _infer_progress_hint 仅作最近阶段标记(排障看引擎状态用,不打印)。
        """
        def _p(frac: float, msg: str) -> None:
            self._infer_progress_hint = msg          # 最近阶段标记(无心跳,不打印)
            if progress is not None:
                try:
                    progress(frac, msg)
                except Exception:  # noqa: BLE001
                    pass

        t0 = time.monotonic()
        cfg = _cfg(sources)
        rss_all = list(cfg["rss_feeds"]) + list(cfg["rss_feeds_intl"])
        with _http_client(headers=_UA) as client:
            raw: list[dict[str, Any]] = []
            _p(0.05, "抓取多平台热榜…")
            raw += self._fetch_hotlists(client, cfg["hotlists"], cfg["per_query_limit"])
            _p(0.20, f"热榜完成 {len(raw)} 条,抓取 RSS({len(rss_all)} 源)…")
            for i, feed in enumerate(cfg["rss_feeds"]):
                raw += self._fetch_rss(client, feed, cfg["per_query_limit"], intl=False)
                _p(0.20 + 0.20 * (i + 1) / max(len(rss_all), 1), f"RSS 国内 {i + 1}/{len(cfg['rss_feeds'])}")
            for j, feed in enumerate(cfg["rss_feeds_intl"]):
                raw += self._fetch_rss(client, feed, cfg["per_query_limit"], intl=True)
                _p(0.20 + 0.20 * (len(cfg["rss_feeds"]) + j + 1) / max(len(rss_all), 1),
                   f"RSS 海外 {j + 1}/{len(cfg['rss_feeds_intl'])}")
            _p(0.42, f"信源抓取完成 raw={len(raw)},过滤+去重…")

            # 合规粗滤:只作用于海外源(国内大平台内容已过平台自审);精判在选题层 LLM 门(同样只审海外)
            passed = [it for it in raw if not it.get("intl") or self._compliant(it, cfg["banned"])]
            # 时效硬门:要"最新",不留旧料。热榜天然实时(无时间戳放行);RSS/searxng **必须**有合法且
            # 在窗内的发表日期,日期缺失/解析失败/超窗一律丢弃(否则源里夹带的旧闻会溜进来)。
            cutoff = datetime.utcnow() - timedelta(hours=cfg["max_age_hours"])
            now_year = datetime.utcnow().year

            def _is_fresh(it: dict[str, Any]) -> bool:
                # 内容年份标记为往年 → 旧料,一律丢(含热榜:HN 提交时间新但内容旧的典型漏网)
                if _content_marked_old(str(it.get("title") or ""), now_year):
                    return False
                if str(it.get("channel") or "").startswith("hotlist:"):
                    return True
                dt = it.get("published_at")
                return dt is not None and dt >= cutoff
            fresh = [it for it in passed if _is_fresh(it)]

            # 本轮 URL 去重 → 库内去重
            seen: set[str] = set()
            uniq: list[dict[str, Any]] = []
            for it in fresh:
                if not it.get("url"):
                    continue
                h = _url_hash(it["url"])
                if h in seen:
                    continue
                seen.add(h)
                it["url_hash"] = h
                uniq.append(it)

        # 采集/筛选分界:curate=False(采集命令)只算基础热度入池;筛选级加工
        # (同题聚类+searxng 富化)是跨源语境的活,归任务执行时对池统一做(curate_pool)。
        if cfg["curate"]:
            clustered = self.curate_pool(
                uniq, sources, progress=lambda f, m: _p(0.50 + 0.45 * f, m))
        else:
            clustered = uniq
            for it in clustered:
                it.setdefault("cluster_size", 1)
                it["heat"] = self._heat(it, cfg["max_age_hours"])
            clustered.sort(key=lambda x: x["heat"], reverse=True)

        stats = {"raw": len(raw), "banned_out": len(raw) - len(passed),
                 "unique_url": len(uniq), "clustered": len(clustered),
                 "elapsed_sec": round(time.monotonic() - t0, 1)}
        logger.info("NewsCollect: 采集完成(待落库)%s", stats,
                    layer="ENGINES", component="NewsCollectEngine")
        # JSON message boundary: calculations above keep datetime; the existing
        # daemons pool already accepts epoch seconds and stores that representation.
        wire_items = []
        for item in clustered:
            value = dict(item)
            published = value.get("published_at")
            if isinstance(published, datetime):
                if published.tzinfo is None:
                    published = published.replace(tzinfo=timezone.utc)
                value["published_at"] = published.timestamp()
            wire_items.append(value)
        return {"clustered": wire_items, "stats": stats}
