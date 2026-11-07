"""CuratorEngine:选题编辑引擎(news_digest N02)——候选池 → 当期选题清单。
(自 src/engines/curator_engine.py 移植:合规/合并/多样性/回验逐行一致;参数注入化。)

职责单一:NewsCollectEngine 的候选池(按热度倒序)→
  ① 合规精判(**只审海外条目**,国内大平台内容已过平台自审):27b 剔除不适合大陆
     大众平台发布的条目(战争伤亡细节/政治立场/领土主权/宗教冲突/色情暴力等);
     另:主选题规则第 0 条对**国内外一体排除时政/政治内容**(领导人活动/政策宣示/
     外交军事/选举等)——简报定位全品类民生资讯,政治不入选;
  ② 同事件合并:跨榜/跨轮同一事件的多条只保留热度最高的一条(语义级,机械聚类兜不住);
  ③ 品类多样性:逐条归类,单一品类 ≤ category_cap(打破信息茧房的落点);
  ④ 精选 pick_count 条(热度优先 + 多样性约束,尽量含 ≥1 条海外);
  ⑤ numbers 提取:仅当摘要中明确含可比较数字序列才产出,且逐值回验"原文出现",防编造。

不写库:选题结果的 mark_used 由管线在**成片成功后**执行(失败不烧素材)。
输出 items 直接对齐 DirectorEngine 入参(title/summary/source/image/numbers?),
并附 url_hash(供 mark_used)与 category(供日志/多样性审计)。

用法:
    with CuratorEngine() as cu:
        res = cu.infer(input_data={"items": pool})   # pool 来自 NewsCollectEngine
    # → {"items": [...选中并排序(头条在前)...], "dropped_intl": n, "categories": {...}}
"""

from __future__ import annotations

import logging
import json
import re
from typing import Any

from .llm_base import ollama_host
logger = logging.getLogger(__name__)
from ..base import BaseModel

_CATS = ("科技", "国际", "财经", "体育", "文娱", "社会", "科学", "其他")

_SYSTEM = "你是资讯简报主编。只输出 JSON,不要任何解释或 markdown 围栏。"


def _cfg(settings: dict | None = None) -> dict:
    """选题参数:调用方注入(管线按任务参数传入),键与默认值同旧 config 读取逻辑。"""
    c = settings or {}
    return {"pick": int(c.get("pick_count") or 7),
            "cap": int(c.get("category_cap") or 2),
            "topk": int(c.get("curator_topk") or 30),
            "ollama_host": str(c.get("ollama_host") or ollama_host()),
            "llm_model": str(c.get("llm_general_model") or "")}


def _safe_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text.strip(), re.S)
    if not m:
        return {}
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def _numbers_verified(numbers: Any, text: str) -> list[list[Any]] | None:
    """numbers 逐值回验:数值必须原样出现在素材文本里(防 LLM 编造)。"""
    if not isinstance(numbers, list) or len(numbers) < 2:
        return None
    out: list[list[Any]] = []
    for d in numbers[:7]:
        if not (isinstance(d, (list, tuple)) and len(d) >= 2):
            return None
        label, val = str(d[0]).strip(), d[1]
        try:
            fv = float(val)
        except (TypeError, ValueError):
            return None
        sv = f"{fv:g}"
        iv = str(int(fv)) if fv == int(fv) else None
        if sv not in text and (iv is None or iv not in text):
            return None
        out.append([label, fv])
    return out


class CuratorEngine(BaseModel):
    """选题主编:合规精判(仅海外)→ 同事件合并 → 品类多样性 → 精选 + numbers 回验。
    
    继承 BaseModel:统一生命周期日志 + 心跳(慢 LLM 选题 ~数十秒)。自身无权重,推理内部起
    LLMGeneralEngine(ollama),故 _load_impl 仅置标记。
    
    接口地址：engines.CuratorEngine
    
    输入（data 为 JSON 对象）：
      init：构造参数对象，可省略。
      kwargs：推理参数对象，按下方参数填写。
      args：位置参数数组，可省略；与 kwargs 对应同一套推理参数，不重复填写。
    
    构造参数（data.init）：
      无额外参数。
    
    推理参数（data.kwargs）：
      input_data：dict[str, Any]；必填。
      settings：dict | None；可省略，默认 None。
      可接收额外关键字参数，具体行为见本引擎说明。
    
    参数与结果说明：
    input_data:{items: 候选池(采集输出,热度倒序)};settings:选题参数(注入)。
    返回 {"items": 选中条目(头条在前,含 category/url_hash), "dropped_intl": n, "categories": 分布}。
    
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

    def _load_impl(self, device_id: str | None = None) -> None:
        self.model = "curator"
        self._model_source = "llm-ollama"

    # ── ① 海外合规精判 ────────────────────────────────────────────────────────
    @staticmethod
    def _screen_intl(llm: Any, cands: list[dict]) -> set[int]:
        intl = [(i, it) for i, it in enumerate(cands) if it.get("intl")]
        if not intl:
            return set()
        lines = "\n".join(f"[{i}] {it['title']} | {str(it.get('summary') or '')[:120]}"
                          for i, it in intl)
        prompt = (
            "以下是海外资讯候选。判断哪些**不适合**在中国大陆大众内容平台发布——"
            "涉及战争/军事行动/伤亡、政治立场与领导人争议、领土主权、宗教民族冲突、"
            "色情暴力、灾难死亡细节的都应剔除;普通科技/科学/商业/文体内容保留。\n\n"
            f"{lines}\n\n只输出 JSON:{{\"banned\": [编号, ...]}}(没有则空数组)")
        try:
            out = str(llm.infer(system=_SYSTEM, prompt=prompt) or "")
            banned = _safe_json(out).get("banned") or []
            return {int(b) for b in banned if isinstance(b, (int, float, str)) and str(b).isdigit()}
        except Exception as exc:  # noqa: BLE001
            logger.warning("Curator: 海外合规判失败,保守全弃 err=%s", exc, extra={'layer': "ENGINES", 'component': "CuratorEngine"})
            return {i for i, _ in intl}   # 审不了就全弃海外(宁缺毋滥)

    # ── ②③④⑤ 选题主决策 ─────────────────────────────────────────────────────
    @staticmethod
    def _select(llm: Any, cands: list[dict], pick: int, cap: int) -> dict:
        lines = "\n".join(
            f"[{i}] 热度{it.get('heat', 0):.0f}{'|海外' if it.get('intl') else ''} "
            f"{it['title']} | {str(it.get('summary') or '')[:110]} | 来源:{it.get('source','')}"
            for i, it in enumerate(cands))
        cats = "/".join(_CATS)
        prompt = (
            f"从以下候选中为今日简报选题(候选里带「海外」标记的是国外资讯)。规则:\n"
            f"0. **排除一切时政/政治内容**(国内外同标准):党政军领导人活动与表态、"
            f"政府会议/政策宣示、外交、军事、选举、政党与意识形态议题一律不选;"
            f"社会民生/科技/财经/文娱/体育/科学不受影响;\n"
            f"1. 同一事件的多条视为一条(不同措辞/不同榜的同一件事),列入 events 合并组;\n"
            f"2. 给每条选中的资讯归类:{cats};\n"
            f"3. 共选 {pick} 条:**国内 {pick // 2} 条 + 海外 {pick // 2} 条**(务必各占一半,打破信息茧房);"
            f"每类最多 {cap} 条;两半内部按热度优先;\n"
            f"4. numbers:仅当该条摘要中明确出现可比较的数字序列(如\"分别为11、18、23\"),"
            f"才输出 numbers=[[\"标签\",数值],...],数值必须原样出现在摘要里,禁止编造;多数条目没有 numbers。\n\n"
            f"{lines}\n\n"
            '只输出 JSON:{"events":[[编号,编号],...],'
            '"selected":[{"id":编号,"category":"科技","numbers":[["标签",数]]}, ...]}')
        out = str(llm.infer(system=_SYSTEM, prompt=prompt) or "")
        return _safe_json(out)

    # ── 推理入口 ─────────────────────────────────────────────────────────────
    @staticmethod
    def _make_llm(host: str, model: str = ""):
        """LLM 工厂(独立方法:host 注入 + 测试可替换)。"""
        from .llm_general import LLMGeneralEngine
        return LLMGeneralEngine(model=model or None, host=host)

    def _infer_impl(self, input_data: dict[str, Any],
                    settings: dict | None = None, **_ignored: Any) -> dict[str, Any]:
        """input_data:{items: 候选池(采集输出,热度倒序)};settings:选题参数(注入)。
        返回 {"items": 选中条目(头条在前,含 category/url_hash), "dropped_intl": n, "categories": 分布}。
        """
        cfgv = _cfg(settings)
        pool = [dict(x) for x in (input_data.get("items") or []) if isinstance(x, dict)]
        if not pool:
            raise ValueError("CuratorEngine: 候选池为空")
        # 候选国内/海外各取一半(pool 已按热度倒序):否则国内热榜热度碾压海外 RSS,LLM 只能看到国内
        half_k = max(1, cfgv["topk"] // 2)
        dom_c = [it for it in pool if not it.get("intl")][:half_k]
        itl_c = [it for it in pool if it.get("intl")][:half_k]
        cands = dom_c + itl_c

        kept: list[dict] = cands
        plan: dict = {}
        with self._make_llm(cfgv["ollama_host"], cfgv["llm_model"]) as llm:
            banned = self._screen_intl(llm, cands)                    # ① 仅海外合规
            kept = [it for i, it in enumerate(cands) if i not in banned]
            plan = self._select(llm, kept, cfgv["pick"], cfgv["cap"])  # ②③④⑤

        # ── 校验与兜底(机械层保证出口合法)────────────────────────────────────
        events: list[set[int]] = []
        for grp in (plan.get("events") or []):
            if isinstance(grp, list) and len(grp) >= 2:
                events.append({int(g) for g in grp if str(g).isdigit()})

        def _event_of(idx: int) -> set[int]:
            for g in events:
                if idx in g:
                    return g
            return {idx}

        pick, cap, half = cfgv["pick"], cfgv["cap"], cfgv["pick"] // 2
        chosen: list[dict] = []
        used_idx: set[int] = set()
        cat_count: dict[str, int] = {}
        nat_count = {"intl": 0, "dom": 0}

        def _side(it: dict) -> str:
            return "intl" if it.get("intl") else "dom"

        def _try_add(idx: int, cat: str, numbers: Any,
                     enforce_nat: bool = True, enforce_cat: bool = True) -> bool:
            if idx < 0 or idx >= len(kept) or idx in used_idx or (_event_of(idx) & used_idx):
                return False
            it = dict(kept[idx])
            side = _side(it)
            if enforce_nat and nat_count[side] >= half:   # 该国别侧已满一半配额
                return False
            cat = cat if cat in _CATS else "其他"
            if enforce_cat and cat_count.get(cat, 0) >= cap:
                return False
            text = f"{it.get('title','')} {it.get('summary','')}"
            nums = _numbers_verified(numbers, text)
            if nums:
                it["numbers"] = nums
            it["category"] = cat
            chosen.append(it)
            used_idx.update(_event_of(idx))
            cat_count[cat] = cat_count.get(cat, 0) + 1
            nat_count[side] += 1
            return True

        # ① 先按 LLM 选择填(守国别各半 + 品类上限)
        for s in (plan.get("selected") or []):
            if len(chosen) >= pick:
                break
            if isinstance(s, dict) and str(s.get("id", "")).isdigit():
                _try_add(int(s["id"]), str(s.get("category") or ""), s.get("numbers"))
        # ② 按热度补齐:先守国别配额补短的一侧,再放开品类,最后放开国别(某侧候选耗尽时)
        for enforce_nat, enforce_cat in ((True, True), (True, False), (False, False)):
            for idx in range(len(kept)):
                if len(chosen) >= pick:
                    break
                _try_add(idx, "其他", None, enforce_nat, enforce_cat)
            if len(chosen) >= pick:
                break

        # 编辑手动「标记」的置顶项 → 强制纳入本期输出(必选);剩余名额用正常选题补齐,截到 pick_count
        pinned = [it for it in pool if it.get("pinned")]
        if pinned:
            pin_hashes = {p.get("url_hash") for p in pinned}
            for p in pinned:
                p.setdefault("category", "其他")   # LLM 未给置顶项归类,兜底
            chosen = (pinned + [c for c in chosen if c.get("url_hash") not in pin_hashes])[:cfgv["pick"]]

        chosen.sort(key=lambda x: x.get("heat", 0), reverse=True)   # 头条=热度最高
        cats = {c["category"]: sum(1 for x in chosen if x["category"] == c["category"])
                for c in chosen}
        n_intl = sum(1 for x in chosen if x.get("intl"))
        logger.info("Curator: 合规预筛剔除海外候选 %d 条 → 选题完成 选中=%d(国内%d/海外%d)品类=%s 头条=%s", len(banned), len(chosen), len(chosen) - n_intl, n_intl, cats, chosen[0]["title"][:24] if chosen else "-", extra={'layer': "ENGINES", 'component': "CuratorEngine"})
        return {"items": chosen, "dropped_intl": len(banned),
                "categories": cats, "balance": {"dom": len(chosen) - n_intl, "intl": n_intl}}
