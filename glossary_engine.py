"""名词对照表生成引擎：引擎层集成多领域持久化知识库。"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Optional

from .llm_base_engine import LLMBaseEngine
from src.common import logger


class GlossaryEngine(LLMBaseEngine):
    """名词对照表生成引擎，引擎层集成多领域持久化知识库。

    知识库目录（默认 data/knowledge/）下每个领域一个 JSON 文件：
        star_citizen.json / cooking.json / history.json / ...

    生命周期：
      _load_impl  → 连接 Ollama，扫描目录加载所有 *.json KB 文件
      _infer_impl → 匹配最佳领域 KB → 注入 prompt → LLM 提取术语 + 输出领域标签
      save_terms  → 保存到 active_domain 对应文件（不存在则新建）

    领域解析优先级（_infer_impl 内）：
      1. 命中已有 KB（≥ min_hits）→ 用命中最多的那个领域（最可靠）
      2. 无命中 → 从 LLM 输出的 DOMAIN: 行解析领域名（自动建档）
      3. 两者皆无 → active_domain = None，不回写

    task 层判断：
        if ge.active_domain:
            ge.save_terms(glossary)
    """
    # _MODEL_NAME = "gemma4:latest"
    _MODEL_NAME = "qwen3.6:27b"
    _THINK = False
    _INFERENCE_PARAMS = {
        "temperature": 0.1,
        "top_p": 0.9,
        "num_ctx": 8192,
    }

    _DEFAULT_KB_DIR = Path("data/knowledge")
    _DEFAULT_MIN_HITS = 2
    _KB_WRITE_LOCK: threading.Lock = threading.Lock()

    def __init__(
        self,
        kb_dir: str | Path | None = None,
        min_hits: int = _DEFAULT_MIN_HITS,
    ) -> None:
        """
        Args:
            kb_dir   : 知识库目录，None 使用默认路径。
            min_hits : 已有 KB 生效的最低命中阈值，命中数不足则视为未知领域。
        """
        super().__init__()
        self._kb_dir: Path = Path(kb_dir) if kb_dir else self._DEFAULT_KB_DIR
        self._min_hits: int = max(1, int(min_hits))
        self._all_kbs: dict[str, dict[str, str]] = {}   # domain → {term: translation}
        # post-infer 元数据，非推理状态
        self._active_domain: str | None = None
        self._kb_was_relevant: bool = False

    # ── 公开属性 ───────────────────────────────────────────────────────────

    @property
    def active_domain(self) -> str | None:
        """上次 infer() 匹配到（或 LLM 检测到）的领域名，None 表示无法确定。"""
        return self._active_domain

    @property
    def kb_was_relevant(self) -> bool:
        """上次 infer() 是否命中了已有 KB（区别于 LLM 新检测的领域）。"""
        return self._kb_was_relevant

    # ── 知识库 I/O ─────────────────────────────────────────────────────────

    def _load_all_kbs(self) -> dict[str, dict[str, str]]:
        result: dict[str, dict[str, str]] = {}
        if not self._kb_dir.exists():
            return result
        for path in sorted(self._kb_dir.glob("*.json")):
            domain = path.stem
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                terms = {
                    str(k): str(v)
                    for k, v in (data.get("terms") or {}).items()
                    if k and v and not str(k).startswith("_")
                }
                result[domain] = terms
            except Exception as exc:
                logger.warning(
                    "KB 文件读取失败 file=%s err=%s", path.name, exc,
                    layer="ENGINE", component="GlossaryEngine",
                )
        return result

    def _load_single_kb(self, path: Path) -> dict[str, str]:
        if not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return {
                str(k): str(v)
                for k, v in (data.get("terms") or {}).items()
                if k and v and not str(k).startswith("_")
            }
        except Exception:
            return {}

    def save_terms(self, new_terms: dict[str, str], domain: str | None = None) -> None:
        """将新术语合并写入对应领域 KB 文件，文件不存在时自动创建。

        Args:
            new_terms : 要保存的 {原文: 译文} 字典。
            domain    : 目标领域（默认使用 active_domain）。
        """
        target = domain or self._active_domain
        if not target:
            logger.warning(
                "save_terms 跳过：active_domain 未确定，无法选择目标 KB",
                layer="ENGINE", component="GlossaryEngine",
            )
            return
        if not new_terms:
            return

        path = self._kb_dir / f"{target}.json"
        with GlossaryEngine._KB_WRITE_LOCK:
            existing = self._load_single_kb(path)
            merged = {**new_terms, **existing}  # existing wins — never overwrite curated entries
            self._kb_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps({"terms": merged}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            self._all_kbs[target] = merged
            net_new = len(merged) - len(existing)
        logger.info(
            "KB 已更新 domain=%s net_new=%s total=%s path=%s",
            target, net_new, len(merged), path.name,
            layer="ENGINE", component="GlossaryEngine",
        )

    # ── 领域匹配 ───────────────────────────────────────────────────────────

    def _find_best_kb(self, text: str) -> tuple[str | None, dict[str, str]]:
        """在所有已加载 KB 中找命中数最多且 ≥ min_hits 的领域。"""
        text_lower = text.lower()
        best_domain: str | None = None
        best_hits: dict[str, str] = {}
        best_count = 0
        for domain, terms in self._all_kbs.items():
            hits = {k: v for k, v in terms.items() if k.lower() in text_lower}
            if len(hits) >= self._min_hits and len(hits) > best_count:
                best_count = len(hits)
                best_domain = domain
                best_hits = hits
        return best_domain, best_hits

    @staticmethod
    def _normalize_domain(raw: str) -> str:
        """把 LLM 输出的领域名规范化为合法文件名 slug。"""
        slug = re.sub(r"[^\w\s-]", "", raw.lower().strip())
        slug = re.sub(r"[\s_-]+", "_", slug).strip("_")
        return slug[:40] or "general"

    # ── 生命周期 ───────────────────────────────────────────────────────────

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        super()._load_impl(device_id)
        self._all_kbs = self._load_all_kbs()
        logger.info(
            "知识库目录已加载 domains=%s min_hits=%s dir=%s",
            list(self._all_kbs.keys()), self._min_hits, self._kb_dir,
            layer="ENGINE", component="GlossaryEngine",
        )

    def _release_resources(self) -> None:
        self._all_kbs = {}
        self._active_domain = None
        self._kb_was_relevant = False
        super()._release_resources()

    # ── 推理 ───────────────────────────────────────────────────────────────

    def _infer_impl(  # type: ignore[override]
        self,
        *,
        asr_text: str,
        target_lang: str,
        meta_title: str = "",
        context_guidance: str = "",
    ) -> dict[str, str]:
        """生成名词对照表，自动匹配领域 KB 或由 LLM 检测新领域。

        Returns:
            {原文术语: 译文术语}
        """
        matched_domain, known = self._find_best_kb(asr_text)
        kb_hit = matched_domain is not None

        system_lines = [
            "You are a terminology extractor for video subtitle localization.",
            "Output lines in the format:  original :: translation",
            "At the very last line, output exactly:  DOMAIN: {short_english_slug}",
            "  (slug = lowercase, underscores, e.g. star_citizen / cooking / history)",
            "Nothing else — no headers, no explanations.",
        ]
        if kb_hit:
            kb_block = "\n".join(f"{s} :: {t}" for s, t in known.items())
            system_lines.append(
                f"\n## Known Translations (use these exactly, do not re-translate)\n{kb_block}"
            )

        prompt_lines: list[str] = [f"Target language: {target_lang}"]
        if meta_title:
            prompt_lines.append(f"Video title: {meta_title}")
        if context_guidance:
            prompt_lines.append(f"Context: {context_guidance}")
        prompt_lines += [
            "",
            "Extract terms that MUST be translated consistently: proper nouns "
            "(people, places, brands, products), technical jargon, acronyms, "
            "and domain-specific vocabulary.",
            "",
            "Rules:",
            "- Skip common words with obvious translations",
            "- Include known translations from the list above unchanged",
            "- Each line: exactly  original :: translation",
            "- Max 40 terms",
            "- Last line: DOMAIN: {slug}",
            "",
            f"Full ASR transcript:\n{asr_text}",
        ]

        messages = [
            {"role": "system", "content": "\n".join(system_lines)},
            {"role": "user",   "content": "\n".join(prompt_lines)},
        ]

        raw: str = super()._infer_impl(messages)
        extracted, detected_domain = self._parse_raw(raw)

        # 领域优先级：KB 命中 > LLM 检测 > None
        if matched_domain:
            final_domain = matched_domain
        elif detected_domain:
            final_domain = self._normalize_domain(detected_domain)
        else:
            final_domain = None

        # 写入 post-call 元数据
        self._active_domain = final_domain
        self._kb_was_relevant = kb_hit

        result = {**extracted, **known} if kb_hit else extracted  # known wins — KB translations take priority

        logger.info(
            "名词对照表生成完成 domain=%s kb_hit=%s extracted=%s total=%s",
            final_domain or "unknown",
            len(known) if kb_hit else 0,
            len(extracted),
            len(result),
            layer="ENGINE", component="GlossaryEngine",
        )
        return result

    # ── 内部工具 ───────────────────────────────────────────────────────────

    @staticmethod
    def _parse_raw(raw: str) -> tuple[dict[str, str], str | None]:
        """解析 LLM 输出，返回 (glossary_dict, domain_slug | None)。"""
        glossary: dict[str, str] = {}
        domain: str | None = None
        for line in raw.splitlines():
            stripped = line.strip()
            if stripped.upper().startswith("DOMAIN:"):
                domain = stripped[7:].strip()
                continue
            if "::" not in stripped:
                continue
            src, _, tgt = stripped.partition("::")
            src = src.strip().strip("-•* \t")
            tgt = tgt.strip()
            if src and tgt:
                glossary[src] = tgt
        return glossary, domain

    def _format_infer_result_summary(
        self, result: object, *, args: tuple, kwargs: dict
    ) -> str:
        if isinstance(result, dict):
            return (
                f"result_glossary(domain={self._active_domain or 'unknown'}, "
                f"terms={len(result)}, kb_hit={self._kb_was_relevant})"
            )
        return super()._format_infer_result_summary(result, args=args, kwargs=kwargs)
