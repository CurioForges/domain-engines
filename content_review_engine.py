"""内容审查引擎：从 ASR 文本检测疑似广告/赞助时间段。"""

from __future__ import annotations

import json
import re
from typing import Any

from src.common import logger
from .llm_base_engine import LLMBaseEngine

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)

_SYSTEM_PROMPT = """\
You are a content moderation assistant analyzing video transcripts.
Identify paid sponsor reads and advertisement segments inserted by the creator.

Criteria for flagging:
- Explicit paid sponsorship reads ("Today's video is sponsored by...", "This video is brought to you by...")
- Ad reads with discount codes, affiliate links, or promotional copy for a product/service
- VPN, app, or service promotions with referral/affiliate links
- Segments clearly labeled as sponsored content
- Reaction/wrap-up sentences immediately following an ad read, even if they are
  short or seemingly unrelated (e.g. "Bam.", "Done.", "Good.", "Yeah.", "Internet.",
  "What a shining endorsement." — these are the creator's ad-reaction filler).
  Include them in the same cut range as the preceding ad.
- Garbled or partially transcribed ad reads still count — look for signals like
  "click on the links", "use my link", "discount", "vpn", "affiliate" even if
  the surrounding text is unclear or truncated.

Do NOT flag:
- Organic product or game mentions in regular commentary
- Like/subscribe/notification bell reminders
- Channel membership or Patreon mentions without a product pitch
- Regular video content, including giveaways run by the game developer (not the creator)

Output a single JSON object with no extra text:
{"cuts": [{"start": <float seconds>, "end": <float seconds>}, ...]}
If no ads found: {"cuts": []}"""


class ContentReviewEngine(LLMBaseEngine):
    """使用本地 LLM 从 ASR 段列表中识别疑似广告时间段。

    infer() 输入：asr_segments（list[dict]，含 start/end/text）
    infer() 输出：list[dict]，每条为 {"start": float, "end": float}
    """

    _MODEL_NAME = "gemma4:latest"
    _THINK = True

    _INFERENCE_PARAMS = {
        "temperature": 0.1,
        "top_p": 0.9,
        "num_ctx": 16384,
    }

    def _infer_impl(  # type: ignore[override]
        self,
        asr_segments: list[dict[str, Any]],
    ) -> list[dict[str, float]]:
        if not asr_segments:
            return []

        lines = []
        for i, seg in enumerate(asr_segments):
            s = float(seg.get("start") or 0)
            e = float(seg.get("end") or 0)
            t = str(seg.get("text") or "").strip()
            lines.append(f"[{i:03d}] {s:.2f}s-{e:.2f}s: {t}")

        prompt = "Transcript segments:\n" + "\n".join(lines) + "\n\nIdentify ad/sponsor segments."
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        raw: str = super()._infer_impl(messages)  # type: ignore[assignment]
        return self._parse_cuts(raw)

    def _parse_cuts(self, raw: str) -> list[dict[str, float]]:
        m = _JSON_RE.search(raw or "")
        if not m:
            logger.warning(
                "ContentReview: LLM 未返回有效 JSON，跳过剪切",
                layer="ENGINE", component="ContentReviewEngine",
            )
            return []
        try:
            data = json.loads(m.group())
        except Exception:
            logger.warning(
                "ContentReview: JSON 解析失败 raw=%s",
                (raw or "")[:300],
                layer="ENGINE", component="ContentReviewEngine",
            )
            return []

        raw_cuts = data.get("cuts") or []
        if not isinstance(raw_cuts, list):
            return []

        ranges: list[tuple[float, float]] = []
        for c in raw_cuts:
            if not isinstance(c, dict):
                continue
            try:
                s, e = float(c["start"]), float(c["end"])
                if e > s:
                    ranges.append((s, e))
            except (KeyError, ValueError, TypeError):
                continue

        return self._merge_ranges(ranges)

    @staticmethod
    def _merge_ranges(
        ranges: list[tuple[float, float]],
        gap_sec: float = 3.0,
    ) -> list[dict[str, float]]:
        """合并相邻/重叠区间；gap_sec 内的间隔视为同一广告段。"""
        if not ranges:
            return []
        merged: list[tuple[float, float]] = [sorted(ranges)[0]]
        for s, e in sorted(ranges)[1:]:
            ms, me = merged[-1]
            if s - me <= gap_sec:
                merged[-1] = (ms, max(me, e))
            else:
                merged.append((s, e))
        return [{"start": s, "end": e} for s, e in merged]
