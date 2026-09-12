"""云端术语翻译引擎(B 路线)——带上下文把未命中 KB 的专名译成目标语,并判 is_term + 置信度。

用 **OpenAI 官方 SDK**(比手搓 httpx 稳):自带重试+退避(尊重 Retry-After)、类型化异常
(``RateLimitError`` / ``APIError``)、超时、连接池,任何 **OpenAI 兼容端点**(``base_url``)通用。
``base_url / model / api_key / temperature`` 由 ``EngineSettings`` 前端可配、S04 注入;三要素空任一
→ ``enabled=False`` → B 停用(仅 C+A)。每唯一词**带上下文**送、要求输出 ``is_term`` + 置信度,
调用方(S04)据此分级(确认词 active / 候选词 pending)。返回 ``{term: {translation, is_term, confidence}}``。
"""
from __future__ import annotations

import json
import re
import time
from typing import Any

from atelier_core.core import logger

# 小批:云端多为**推理模型**(思维链单独计费/耗时),词多了非线性膨胀 → 又慢又易撞额度。小批控住。
_BATCH = 15
_MAX_TOKENS = 8000     # 输出上限安全网(容推理 + JSON)
_TIMEOUT = 300.0       # 推理模型生成慢
_MAX_RETRIES = 2       # SDK 内建重试次数(429/5xx/超时;自带指数退避 + 尊重 Retry-After)
_BATCH_PAUSE = 1.5     # 批间小停,降限流概率
_JSON_ARRAY_RE = re.compile(r"\[.*\]", re.DOTALL)


def _extract_json_array(content: str) -> list[dict]:
    """从模型回复里抠出 JSON 数组(容 markdown 代码围栏 / 前后杂言)。解析失败返回 []。"""
    m = _JSON_ARRAY_RE.search(content or "")
    if not m:
        return []
    try:
        arr = json.loads(m.group(0))
        return arr if isinstance(arr, list) else []
    except (json.JSONDecodeError, ValueError):
        return []


class CloudTermTranslator:
    """云端大模型术语翻译(带上下文 + is_term 判定)。构造参由 EngineSettings 注入;三要素齐才启用。"""

    def __init__(self, base_url: str = "", model: str = "", api_key: str = "",
                 temperature: float = 0.0) -> None:
        self._base = (base_url or "").rstrip("/")
        self._model = model or ""
        self._key = api_key or ""
        self._temp = float(temperature)
        self._client: Any = None

    @property
    def enabled(self) -> bool:
        """三要素(base_url/model/api_key)齐全才启用;缺任一 → B 停用。"""
        return bool(self._base and self._model and self._key)

    def _get_client(self) -> Any:
        """惰性建 OpenAI 客户端(SDK 管重试/退避/超时/连接池);任何 OpenAI 兼容端点通用。"""
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(base_url=self._base, api_key=self._key,
                                  max_retries=_MAX_RETRIES, timeout=_TIMEOUT)
        return self._client

    def translate_terms(self, items: list[dict], target_language: str = "简体中文",
                        domain_desc: str = "") -> dict[str, dict]:
        """``items=[{term, context}]`` → ``{term: {translation, is_term, confidence, gloss}}``。
        未启用/空/失败均返回 {}(B 是增强,降级不拖垮 S04);分批 + 限流短路。"""
        if not self.enabled or not items:
            return {}
        from openai import RateLimitError

        out: dict[str, dict] = {}
        for i in range(0, len(items), _BATCH):
            if i:
                time.sleep(_BATCH_PAUSE)
            try:
                out.update(self._call(items[i:i + _BATCH], target_language, domain_desc))
            except RateLimitError:                    # SDK 重试后仍限流/额度触顶 → 短路整轮,不砸墙
                logger.warning("云端术语翻译:限流/额度触顶(SDK 重试后仍失败),跳过剩余 %d 批",
                               (len(items) - i + _BATCH - 1) // _BATCH,
                               layer="ENGINES", component="CloudTermTranslator")
                break
            except Exception as exc:   # noqa: BLE001 — 其它单批错误降级跳过,不中断整轮
                logger.warning("云端术语翻译失败(降级跳过本批)err=%s", exc,
                               layer="ENGINES", component="CloudTermTranslator")
        return out

    def _call(self, chunk: list[dict], target_language: str, domain_desc: str) -> dict[str, dict]:
        sys = (
            f"You are a terminology reviewer and translator for {target_language} video localization. "
            "Each input term comes from ASR and may be a genuine proper noun / domain term, OR just a "
            "common word that got capitalized at sentence start. For each, decide using its context:\n"
            "- is_term: true ONLY if it is a genuine proper noun or domain-specific term worth a glossary "
            "entry (person / place / organization / product / faction / in-domain jargon); false for "
            "ordinary words (hello, perfect, sometimes, generic verbs/adjectives) AND for any date/time/"
            "number (month names, weekdays, years like 2026, quantities, durations, ordinals).\n"
            f"- translation: its correct {target_language} localized name (use context; disambiguate "
            "homographs; follow the domain's established conventions).\n"
            "- confidence: 0..1, your certainty of the translation.\n"
            f"- gloss: a SHORT {target_language} note (≤12 words) of what the term IS "
            "(e.g. a spaceship manufacturer / a place / a person), so a translator understands it; "
            'empty string for ordinary words (is_term=false).\n'
            'Return ONLY a JSON array [{"term": <original>, "is_term": true|false, '
            '"translation": <target>, "confidence": <0..1>, "gloss": <short note or "">}]. '
            "No commentary, no markdown."
        )
        if domain_desc:
            sys += f"\nDomain: {domain_desc}"
        lines = [json.dumps({"term": it["term"], "context": it.get("context", "")}, ensure_ascii=False)
                 for it in chunk]
        user = "Translate these terms (each with its context):\n[" + ",\n".join(lines) + "]"

        resp = self._get_client().chat.completions.create(
            model=self._model, temperature=self._temp, max_tokens=_MAX_TOKENS,
            messages=[{"role": "system", "content": sys},
                      {"role": "user", "content": user}])
        content = resp.choices[0].message.content or ""

        result: dict[str, dict] = {}
        for e in _extract_json_array(content):
            if not isinstance(e, dict):
                continue
            t = str(e.get("term", "")).strip()
            tr = str(e.get("translation", "")).strip()
            if t and tr:
                try:
                    conf = float(e.get("confidence", 0.0) or 0.0)
                except (TypeError, ValueError):
                    conf = 0.0
                result[t] = {"translation": tr, "confidence": conf,
                             "is_term": bool(e.get("is_term", False)),
                             "gloss": str(e.get("gloss", "") or "").strip()}
        return result
