"""DirectorEngine:简报导演引擎——传入一期文案素材,输出片段结构化数据(喂 SlideEngine)。
(自 src/engines/director_engine.py 移植:提示词/校验/兜底逐行一致;host 注入化。)

职责单一:选题后的条目列表 → 27b 做**版式决策与卡面文案**,产出有序片段计划:
  cover(片头,自动组装头条预告)→ 逐条(kind ∈ headline/item/stat/quote 由内容决定,
  标题/要点带 **强调** 标注,stat 卡仅在素材给出数字序列时才配 data 图表)→ outro(片尾,
  来源墙自动汇总)。每段附「narration 口播稿」(播报体),供 TTS 合成后以真实时长驱动
  SlideEngine 的 duration——本引擎不定时长、不渲染,只做"导演"这一件事。

组合引擎(编排 LLMGeneralEngine,自身无重资源),继承 BaseModel 统一生命周期与心跳。

用法:
    with DirectorEngine() as d:
        plan = d.infer(input_data={
            "brand": "科技日报·AI 简报", "date": "2026.07.04 · 星期六", "episode": 12,
            "items": [{"title": "...", "summary": "...", "source": "机器之心",
                       "image": "可选 C4 对象或 URL", "numbers": [["5月",1.1],["6月",1.8]]}, ...],
        })
    # plan = {"segments": [{"spec": {...SlideEngine input_data...},
    #                        "narration": "口播文本", "fly_out": bool}, ...]}
"""

from __future__ import annotations

import logging
import json
import re
from typing import Any

from .llm_base import ollama_host
logger = logging.getLogger(__name__)
from ..base import BaseModel

_KIND_SET = {"headline", "item", "stat", "quote"}

_SYSTEM = (
    "你是简报视频导演,负责把资讯条目编排成版面卡片。只输出 JSON,不要任何解释或 markdown 围栏。"
)


def _safe_json(text: str) -> dict:
    text = text.strip()
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {}
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


class DirectorEngine(BaseModel):
    """简报导演:一期文案素材 → 片段结构化计划(SlideEngine spec + 口播稿)。
    
    继承 BaseModel:统一生命周期日志 + 心跳(慢 LLM 编排)。自身无权重,_load_impl 仅置标记。
    
    接口地址：engines.DirectorEngine
    
    输入（data 为 JSON 对象）：
      init：构造参数对象，可省略。
      kwargs：推理参数对象，按下方参数填写。
      args：位置参数数组，可省略；与 kwargs 对应同一套推理参数，不重复填写。
    
    构造参数（data.init）：
      无额外参数。
    
    推理参数（data.kwargs）：
      input_data：dict[str, Any]；必填。
      可接收额外关键字参数，具体行为见本引擎说明。
    
    参数与结果说明：
    input_data:{brand, date, episode, items:[{title, summary, source, image?, numbers?}]}。
    返回 {"segments": [{"spec": SlideEngine入参, "narration": 口播稿, "fly_out": bool}, ...]}——
    首段 cover、末段 outro(fly_out=False),中间逐条;spec 已注入 brand/date/index/image/source。
    
    返回值：
      dict[str, Any]
      普通值直接返回；图像、数组和张量返回引擎域文件引用，可传给后续引擎还原。
    
    执行约定：
      本域内串行完成加载、推理和资源释放；失败返回 execution_failed。
      call_id 可选，用于业务调用去重与取消；不传时采用内核 message_id。
      job_id、attempt、step 为可选审计字段。模型依赖与权重在实际调用时检查。
    """

    ENV = 'hf4-media'
    MODEL_PARALLEL = True   # 本地 Ollama 客户端：跨卡分片由服务端负责，不按卡复制

    _RECLAIM_AFTER_INFER = False

    @staticmethod
    def _make_llm(host: str, model: str = ""):
        """LLM 工厂(独立方法:host 注入 + 测试可替换)。"""
        from .llm_general import LLMGeneralEngine
        return LLMGeneralEngine(model=model or None, host=host)

    def _load_impl(self, device_id: str | None = None) -> None:
        self.model = "director"
        self._model_source = "llm-ollama"

    # ── 27b 提示词 ───────────────────────────────────────────────────────────
    @staticmethod
    def _prompt(items: list[dict], episode: Any) -> str:
        lines = []
        for i, it in enumerate(items, 1):
            nums = it.get("numbers") or []
            lines.append(
                f"[{i}] 标题:{str(it.get('title') or '').strip()}\n"
                f"    摘要:{str(it.get('summary') or '').strip()[:300]}\n"
                f"    来源:{str(it.get('source') or '').strip()}"
                + (f"\n    配图:有" if it.get("image") else "")
                + (f"\n    数字序列:{json.dumps(nums, ensure_ascii=False)}" if nums else ""))
        body = "\n".join(lines)
        return f"""为第 {episode} 期简报视频编排 {len(items)} 个条目。逐条决定卡型并产出卡面文案与口播稿。

卡型规则:
- 第 1 条固定 "headline"(头条);
- 内容以一个关键数字为核心 → "stat"(须给 stat 字段如 "$2.3B"/"41%";**仅当素材提供了数字序列**才附 data);
- 内容是某人观点/言论 → "quote"(title=引文原句,凝练到 30 字内);
- 其余 → "item"。

文案规则(全部简体中文、播报体、不得编造素材之外的事实):
- title:卡面标题 ≤20 字,把最关键的词用 **词** 包住(每题 1 处);quote 卡 title 即引文;
- points:2~3 条要点,每条 ≤22 字,关键词 **加粗**(每条 ≤1 处);quote 卡不需要 points;
- tag:2~4 字分区名(如 今日头条/快讯/数据/观点/前沿);
- narration:该条口播稿,60~90 字,口语播报体,结尾自然;
- cover_preview:全期 3 条最抓人的超短预告(每条 ≤10 字);
- cover_title:本期主题短语(≤8 字,可含 **强调**)。

条目素材:
{body}

只输出 JSON:
{{"cover_title":"..","cover_preview":["..","..",".."],
 "segments":[{{"i":1,"kind":"headline","tag":"..","title":"..","points":["..",".."],
   "stat":"仅stat卡","data_title":"仅stat卡有data时","narration":".."}}, ...]}}"""

    # ── 计划校验与兜底 ────────────────────────────────────────────────────────
    @staticmethod
    def _fallback_seg(i: int, it: dict) -> dict:
        title = str(it.get("title") or "").strip()[:20]
        summary = str(it.get("summary") or "").strip()
        return {"i": i, "kind": "headline" if i == 1 else "item", "tag": "快讯",
                "title": title, "points": [summary[:22]] if summary else [],
                "narration": (summary or title)[:90]}

    # ── 推理入口:文案素材 → 片段计划 ─────────────────────────────────────────
    def _infer_impl(self, input_data: dict[str, Any], **_ignored: Any) -> dict[str, Any]:
        """input_data:{brand, date, episode, items:[{title, summary, source, image?, numbers?}]}。
        返回 {"segments": [{"spec": SlideEngine入参, "narration": 口播稿, "fly_out": bool}, ...]}——
        首段 cover、末段 outro(fly_out=False),中间逐条;spec 已注入 brand/date/index/image/source。
        """
        brand = str(input_data.get("brand") or "").strip()
        date = str(input_data.get("date") or "").strip()
        episode = input_data.get("episode") or ""
        items: list[dict] = [dict(x) for x in (input_data.get("items") or []) if isinstance(x, dict)]
        if not items:
            raise ValueError("DirectorEngine: items 为空,无法编排")

        raw = ""
        try:
            with self._make_llm(str(input_data.get("ollama_host") or ollama_host()),
                                str(input_data.get("llm_general_model") or "")) as llm:
                raw = str(llm.infer(system=_SYSTEM, prompt=self._prompt(items, episode)) or "")
        except Exception as exc:  # noqa: BLE001
            logger.warning("DirectorEngine: LLM 编排失败,走兜底 err=%s", exc, extra={'layer': "ENGINES", 'component': "DirectorEngine"})
        plan = _safe_json(raw)

        # 逐条对齐校验:kind 白名单、按 i 匹配素材、缺失即兜底;stat 的 data 只信素材 numbers
        seg_by_i = {int(s.get("i") or 0): s for s in (plan.get("segments") or []) if isinstance(s, dict)}
        n = len(items)
        common = {"brand": brand, "date": date}
        segments: list[dict[str, Any]] = []

        cover_title = str(plan.get("cover_title") or "AI 简报").strip() or "AI 简报"
        preview = [str(p).strip() for p in (plan.get("cover_preview") or []) if str(p).strip()][:3]
        if not preview:
            preview = [str(it.get("title") or "")[:10] for it in items[:3]]
        segments.append({
            "narration": f"欢迎收看第{episode}期简报,今天为你带来{n}条资讯。" if episode else f"欢迎收看,今天为你带来{n}条资讯。",
            "fly_out": True,
            "spec": {"kind": "cover", **common, "tag": "DAILY BRIEFING", "title": cover_title,
                     "subtitle": (f"第 {episode} 期 · " if episode else "") + f"今日 {n} 条",
                     "points": preview},
        })

        for i, it in enumerate(items, 1):
            s = seg_by_i.get(i) or self._fallback_seg(i, it)
            kind = str(s.get("kind") or "").strip()
            if kind not in _KIND_SET:
                kind = "headline" if i == 1 else "item"
            if i == 1:
                kind = "headline"
            spec: dict[str, Any] = {
                "kind": kind, **common,
                "tag": str(s.get("tag") or "").strip()[:6] or ("今日头条" if i == 1 else "快讯"),
                "title": str(s.get("title") or it.get("title") or "").strip(),
                "points": [str(p).strip() for p in (s.get("points") or []) if str(p).strip()][:4],
                "source": str(it.get("source") or "").strip(),
                "index": (i, n),
            }
            if it.get("image"):
                spec["image"] = it["image"]
            if kind == "stat":
                spec["stat"] = str(s.get("stat") or "").strip()
                nums = it.get("numbers") or []          # data 只来自素材,防 LLM 编造
                if isinstance(nums, list) and len(nums) >= 2:
                    spec["data"] = [[str(d[0]), d[1]] for d in nums if len(d) >= 2][:7]
                    if s.get("data_title"):
                        spec["data_title"] = str(s["data_title"]).strip()
                if not spec["stat"]:                    # 没提炼出大数字 → 降级 item
                    spec["kind"] = "item"
                    spec.pop("data", None); spec.pop("data_title", None)
            if kind == "quote":
                spec.pop("points", None)
            narration = str(s.get("narration") or "").strip() or self._fallback_seg(i, it)["narration"]
            segments.append({"narration": narration, "fly_out": True, "spec": spec})

        # 收尾段不走 LLM:完全由前序数据 + 确定性轮换文案构建(按日期轮换,同日稳定)
        # 注:简介已不放原文链接(只列标题+来源名),片尾文案不得再指向"简介链接"
        _OUTRO_LINES = ("点赞关注,明天同一时间见", "关注不迷路,每天三分钟看懂前沿",
                        "喜欢就点个赞,我们明天见", "更多详情见本期简介,明天见")
        outro_line = _OUTRO_LINES[sum(ord(c) for c in date) % len(_OUTRO_LINES)] if date else _OUTRO_LINES[0]
        sources = list(dict.fromkeys(str(it.get("source") or "").strip() for it in items if it.get("source")))
        segments.append({
            "narration": f"以上就是本期全部内容,{outro_line}。",
            "fly_out": False,   # 片尾定格,不飞出
            "spec": {"kind": "outro", **common, "tag": "THE END", "title": "今日简报**完**",
                     "subtitle": outro_line, "points": sources[:8]},
        })

        logger.info("DirectorEngine: 编排完成 条目=%d 片段=%d 卡型=%s", n, len(segments), [seg["spec"]["kind"] for seg in segments], extra={'layer': "ENGINES", 'component': "DirectorEngine"})
        return {"segments": segments}
