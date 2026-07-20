"""名词对照表生成引擎：3-pass 架构 — 领域检测 → 术语提取 → KB查询 + LLM翻译。
(自 src/engines/glossary_engine.py 移植,业务逻辑零改动,仅换 logger/base import;
知识库目录仍为 data/knowledge/,与旧系统共用。)
"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Optional

from .llm_base import LLMBaseEngine
from ... import logger


class GlossaryEngine(LLMBaseEngine):
    """名词对照表生成引擎，3-pass 架构。

    知识库目录（默认 data/knowledge/）下每个领域一个 JSON 文件：
        star_citizen.json / blender.json / ...

    JSON 格式：
        {
          "domain": "star_citizen",
          "description": "Star Citizen space simulator — ...",
          "terms": { "原文": "译文", ... }
        }

    3-Pass 生命周期：
      Pass 1 _detect_domain  → 若已知领域输出 DOMAIN: slug，否则输出 DESC: text
      Pass 2 _extract_terms  → 纯术语提取，只输出原文词条列表，无翻译
      Pass 3 _translate_terms → 程序化 KB 查询 + LLM 仅翻译未命中词条

    task 层判断：
        if ge.active_domain:
            ge.save_terms(glossary)
    """
    _MODEL_NAME = "qwen3.6:27b"
    _THINK = False
    _INFERENCE_PARAMS = {
        "temperature": 0.1,
        "top_p": 0.9,
        "num_ctx": 131072,
    }
    # 术语提取/翻译不设条数上限(求全),但输出 token 必须给足 —— 否则 ollama 默认输出预算
    # 偏小会把较长的词条列表/译文列表悄悄截断,"去上限"形同虚设。8192 行短文本足够覆盖
    # 数百条术语;模型遇 EOS 自然停,设大无副作用。
    _LIST_OUTPUT_TOKENS = 8192
    # Pass 1 领域检测样本:跨全文均匀取若干段拼成(而非只截开头)。开场常是问候/赞助口播,
    # 不含领域专名;头/中/尾均匀采样能稳定命中分散在正片里的专名,提高领域识别准确率。
    _DETECT_SAMPLE_CHARS = 900     # 样本总规模(字符)
    _DETECT_SAMPLE_WINDOWS = 3     # 均匀取这么多段(头/中/尾)

    _DEFAULT_KB_DIR = Path("data/knowledge")
    _KB_WRITE_LOCK: threading.Lock = threading.Lock()

    def __init__(self, kb_dir: str | Path | None = None) -> None:
        super().__init__()
        self._kb_dir: Path = Path(kb_dir) if kb_dir else self._DEFAULT_KB_DIR
        self._all_kbs: dict[str, dict[str, str]] = {}  # domain → {term: translation}
        self._kb_descs: dict[str, str] = {}             # domain → description
        self._active_domain: str | None = None
        self._detected_desc: str | None = None
        self._kb_was_relevant: bool = False

    # ── 公开属性 ───────────────────────────────────────────────────────────

    @property
    def active_domain(self) -> str | None:
        """上次 infer() 匹配到（或 LLM 检测到）的领域名，None 表示无法确定。"""
        return self._active_domain

    @property
    def kb_was_relevant(self) -> bool:
        """上次 infer() 是否命中了已有 KB。"""
        return self._kb_was_relevant

    # ── 知识库 I/O ─────────────────────────────────────────────────────────

    def _load_all_kbs(self) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
        """扫描 KB 目录，返回 (terms_map, desc_map)。"""
        terms_map: dict[str, dict[str, str]] = {}
        desc_map: dict[str, str] = {}
        if not self._kb_dir.exists():
            return terms_map, desc_map
        for path in sorted(self._kb_dir.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                domain = data.get("domain") or path.stem
                terms = {
                    str(k): str(v)
                    for k, v in (data.get("terms") or {}).items()
                    if k and v and not str(k).startswith("_")
                }
                terms_map[domain] = terms
                if desc := data.get("description"):
                    desc_map[domain] = str(desc)
            except Exception as exc:
                logger.warning(
                    "KB 文件读取失败 file=%s err=%s", path.name, exc,
                    layer="ENGINES", component="GlossaryEngine",
                )
        return terms_map, desc_map

    def _load_single_kb(self, path: Path) -> tuple[dict[str, str], dict]:
        """读取单个 KB 文件，返回 (terms, metadata_without_terms)。"""
        if not path.exists():
            return {}, {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            terms = {
                str(k): str(v)
                for k, v in (data.get("terms") or {}).items()
                if k and v and not str(k).startswith("_")
            }
            meta = {k: v for k, v in data.items() if k != "terms"}
            return terms, meta
        except Exception:
            return {}, {}

    def save_terms(self, new_terms: dict[str, str], domain: str | None = None) -> None:
        """将新术语合并写入对应领域 KB 文件，文件不存在时自动创建。

        已有词条不可修改（existing wins）。保留文件中已有的 domain / description 元数据。
        """
        target = domain or self._active_domain
        if not target:
            logger.warning(
                "save_terms 跳过：active_domain 未确定，无法选择目标 KB",
                layer="ENGINES", component="GlossaryEngine",
            )
            return
        if not new_terms:
            return

        path = self._kb_dir / f"{target}.json"
        with GlossaryEngine._KB_WRITE_LOCK:
            existing_terms, meta = self._load_single_kb(path)

            def _is_domain_term(k: str) -> bool:
                if any(ch.isupper() for ch in k):
                    return True
                return len(k.split()) >= 2
            filtered_new = {k: v for k, v in new_terms.items() if _is_domain_term(k)}
            merged = {**filtered_new, **existing_terms}  # existing wins

            out: dict = {}
            out["domain"] = meta.get("domain") or target
            existing_desc = meta.get("description")
            if existing_desc:
                out["description"] = existing_desc
            elif self._detected_desc:
                out["description"] = self._detected_desc
            out["terms"] = merged

            self._kb_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
            self._all_kbs[target] = merged
            net_new = len(merged) - len(existing_terms)

        logger.info(
            "KB 已更新 domain=%s net_new=%s total=%s path=%s",
            target, net_new, len(merged), path.name,
            layer="ENGINES", component="GlossaryEngine",
        )

    # ── 内部工具 ───────────────────────────────────────────────────────────

    @staticmethod
    def _sample_excerpt(text: str, total_chars: int, windows: int) -> str:
        """跨全文均匀采样拼成检测样本:头/中/尾各取一段,避免只看开场套话漏掉领域专名。

        短文本(≤ total_chars)直接整体返回。否则取 windows 个等距窗口(含首含尾),
        每段 total_chars/windows 字符,用 ' … ' 连接。
        """
        text = text.strip()
        if windows <= 1 or len(text) <= total_chars:
            return text[:total_chars]
        win = max(1, total_chars // windows)
        span = len(text) - win
        parts = [text[round(i * span / (windows - 1)):][:win] for i in range(windows)]
        return " … ".join(p.strip() for p in parts if p.strip())

    @staticmethod
    def _normalize_slug(raw: str) -> str:
        """将任意文本规范化为合法文件名 slug。"""
        slug = raw.lower().strip()
        slug = re.sub(r"[\s\-]+", "_", slug)
        slug = re.sub(r"[^a-z0-9_]", "", slug)
        return slug[:40]

    @staticmethod
    def _normalize_domain(raw: str) -> str:
        """从自然语言描述中衍生 slug（取前 2 词，避免过长）。"""
        words = re.sub(r"[^\w\s]", "", raw.lower()).split()[:2]
        return re.sub(r"_+", "_", "_".join(words)).strip("_")[:40] or "general"

    # ── Pass 1：领域检测 ──────────────────────────────────────────────────

    def _detect_domain(
        self, asr_text: str, meta_title: str = ""
    ) -> tuple[str | None, str | None]:
        """Pass 1：已知领域 → DOMAIN: slug，未知领域 → DESC: one-line description。

        Returns:
            (domain_slug | None, description | None)
        """
        excerpt = self._sample_excerpt(
            asr_text, self._DETECT_SAMPLE_CHARS, self._DETECT_SAMPLE_WINDOWS
        )

        if self._kb_descs:
            domain_list = "\n".join(
                f"- {slug}: {desc}" for slug, desc in self._kb_descs.items()
            )
            known_section = (
                "If the content belongs to one of these domains, reply with:\n"
                "  DOMAIN: <slug>\n\n"
                "Known domains:\n" + domain_list
            )
        else:
            known_section = "No known domains are available."

        user_lines = [
            known_section,
            "",
            "If the content does NOT match any known domain, reply with:",
            "  DESC: <description of the SUBJECT AREA / DOMAIN — NOT this specific video>",
            "  Rules for DESC:",
            "    • Mention the specific game/software/field by name",
            "    • List key proper nouns: character names, brands, ship/product names, locations, factions",
            "    • These proper nouns are what make this domain unique and matchable in the future",
            "    • Max 200 chars",
            "  Good example:  'Star Citizen space sim — ships (Carrack, Idris, Hammerhead), manufacturers (Aegis, Drake, Anvil), locations (Stanton, Pyro, Area18), developer CIG'",
            "  Bad example:   'Star Citizen space simulation game — ships, factions, locations, game mechanics'  (too generic)",
            "",
            "Output EXACTLY ONE LINE — either DOMAIN: or DESC:. Nothing else.",
            "",
        ]
        if meta_title:
            user_lines.append(f"Video title: {meta_title}")
        user_lines.append(f"Transcript excerpt:\n{excerpt}")

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a domain classifier for video content. "
                    "Reply with exactly one line: either DOMAIN: <slug> or DESC: <description>."
                ),
            },
            {"role": "user", "content": "\n".join(user_lines)},
        ]

        try:
            raw: str = super()._infer_impl(messages, temperature=0.0, num_ctx=8192)  # type: ignore
        except Exception as exc:
            logger.warning(
                "Pass 1 领域检测失败 err=%s", exc,
                layer="ENGINES", component="GlossaryEngine",
            )
            return None, None

        for line in raw.strip().splitlines():
            stripped = line.strip()
            upper = stripped.upper()
            if upper.startswith("DOMAIN:"):
                slug = self._normalize_slug(stripped[7:].strip())
                if slug and slug != "none" and slug in self._kb_descs:
                    logger.info(
                        "Pass 1: 已知领域匹配 domain=%s", slug,
                        layer="ENGINES", component="GlossaryEngine",
                    )
                    return slug, None
            elif upper.startswith("DESC:"):
                desc = stripped[5:].strip() or None
                if desc:
                    logger.info(
                        "Pass 1: 未知领域，生成描述 desc=%r", desc,
                        layer="ENGINES", component="GlossaryEngine",
                    )
                    return None, desc

        logger.info(
            "Pass 1: 未解析到有效输出 raw=%r", raw[:120],
            layer="ENGINES", component="GlossaryEngine",
        )
        return None, None

    # ── Pass 2：术语提取 ──────────────────────────────────────────────────

    def _extract_terms(
        self,
        asr_text: str,
        meta_title: str = "",
        context_guidance: str = "",
        domain_context: str = "",
    ) -> list[str]:
        """Pass 2：从 ASR 文本中提取需要一致翻译的原文词条。

        只输出词条列表，不翻译。每行一个词条，**不设条数上限**——求全：精度由
        领域过滤约束保证，召回不再被截断(专名密集的视频可超百条)。
        domain_context 来自 Pass 1 的领域描述，限定提取范围。
        """
        user_lines: list[str] = []
        if meta_title:
            user_lines.append(f"Video title: {meta_title}")
        if domain_context:
            user_lines.append(f"Domain: {domain_context}")
        if context_guidance:
            user_lines.append(f"Context: {context_guidance}")
        user_lines += [
            "",
            "Extract terms that MUST be translated consistently:",
            "- Proper nouns specific to this domain: character/entity names, brand names, product names, location names",
            "- Technical jargon and domain-specific vocabulary (game mechanics, software features, field-specific concepts)",
            "- Acronyms and abbreviations unique to this domain",
        ]
        if domain_context:
            user_lines += [
                "- ONLY include terms that are relevant to the domain described above",
                "- Do NOT include generic words, common verbs, or terms unrelated to this domain",
            ]
        else:
            user_lines.append("- Do NOT include common words with obvious translations")
        user_lines += [
            "",
            "Output ONLY the original terms, one per line. No translations. No bullets. No numbers.",
            "Be EXHAUSTIVE — list EVERY distinct qualifying term; do NOT stop early and do NOT cap the count.",
            "Quality bar: include a term ONLY if it genuinely meets the criteria above; list each distinct term exactly once.",
            "",
            f"Full transcript:\n{asr_text}",
        ]

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a domain-aware terminology extractor for subtitle localization. "
                    "Extract ONLY terms that are specific and important to the given domain. "
                    "Output ONLY source-language terms — one term per line, nothing else."
                ),
            },
            {"role": "user", "content": "\n".join(user_lines)},
        ]

        raw: str = super()._infer_impl(messages, num_predict=self._LIST_OUTPUT_TOKENS)  # type: ignore
        terms: list[str] = []
        seen: set[str] = set()
        for line in raw.strip().splitlines():
            term = line.strip().strip("-•*1234567890. \t")
            if not term or len(term) > 80:
                continue
            key = term.lower()          # 大小写不敏感去重(无上限后重复项更需剔除)
            if key in seen:
                continue
            seen.add(key)
            terms.append(term)
        return terms

    # ── Pass 3：KB 查询 + LLM 翻译 ───────────────────────────────────────

    def _translate_terms(
        self,
        terms: list[str],
        known_kb: dict[str, str],
        target_lang: str,
        meta_title: str = "",
        domain_context: str = "",
    ) -> dict[str, str]:
        """Pass 3：程序化 KB 查询命中的词条，LLM 仅翻译剩余未命中词条。

        Returns: {term: translation}
        """
        result: dict[str, str] = {}
        unmatched: list[str] = []

        # kb_lower: 小写 key → 译文；kb_canonical: 小写 key → KB 原始 key（保留规范大小写）
        kb_lower: dict[str, str] = {k.lower(): v for k, v in known_kb.items()}
        kb_canonical: dict[str, str] = {k.lower(): k for k in known_kb}
        for term in terms:
            key = term.lower()
            hit = kb_lower.get(key)
            if hit is not None:
                result[kb_canonical[key]] = hit  # 用 KB 规范 key，不用 LLM 提取的大小写
            else:
                unmatched.append(term)

        logger.info(
            "Pass 3: KB 命中 %s / %s 词条，LLM 翻译 %s 词条",
            len(result), len(terms), len(unmatched),
            layer="ENGINES", component="GlossaryEngine",
        )

        if not unmatched:
            return result

        terms_block = "\n".join(unmatched)
        user_lines = [f"Target language: {target_lang}"]
        if meta_title:
            user_lines.append(f"Video title: {meta_title}")
        if domain_context:
            user_lines.append(f"Domain: {domain_context}")
        user_lines += [
            "",
            "Translate each term below. Output ONLY lines in this exact format:",
            "  original :: translation",
            "Rules:",
            "- Use the domain-appropriate translation convention for proper nouns.",
            "- Preserve the original word order in the translation (e.g. 'Anvil Odin' → '铁砧奥丁', not '奥丁铁砧').",
            "- No headers, no explanations, no bullets.",
            "",
            f"Terms to translate:\n{terms_block}",
        ]

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a domain-aware terminology translator for video subtitle localization. "
                    "Output ONLY lines in the format: original :: translation"
                ),
            },
            {"role": "user", "content": "\n".join(user_lines)},
        ]

        raw: str = super()._infer_impl(messages, num_predict=self._LIST_OUTPUT_TOKENS)  # type: ignore
        for line in raw.strip().splitlines():
            stripped = line.strip()
            if "::" not in stripped:
                continue
            src, _, tgt = stripped.partition("::")
            src = src.strip().strip("-•* \t")
            tgt = tgt.partition("::")[0].strip()
            if src and tgt:
                result[src] = tgt

        return result

    # ── 生命周期 ───────────────────────────────────────────────────────────

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        super()._load_impl(device_id)
        self._all_kbs, self._kb_descs = self._load_all_kbs()
        logger.info(
            "知识库目录已加载 domains=%s classifiable=%s dir=%s",
            list(self._all_kbs.keys()),
            list(self._kb_descs.keys()),
            self._kb_dir,
            layer="ENGINES", component="GlossaryEngine",
        )

    def _release_resources(self) -> None:
        self._all_kbs = {}
        self._kb_descs = {}
        self._active_domain = None
        self._detected_desc = None
        self._kb_was_relevant = False
        super()._release_resources()

    # ── 主推理入口 ─────────────────────────────────────────────────────────

    def _infer_impl(  # type: ignore[override]
        self,
        *,
        asr_text: str,
        target_lang: str,
        meta_title: str = "",
        context_guidance: str = "",
    ) -> dict[str, str]:
        """3-pass 名词对照表生成。

        Pass 1: 领域检测（已知→slug，未知→description）
        Pass 2: 术语提取（纯原文词条列表，无翻译）
        Pass 3: 程序化 KB 查询 + LLM 翻译未命中词条
        """
        # ── Pass 1 ─────────────────────────────────────────────────────────
        matched_domain, detected_desc = self._detect_domain(asr_text, meta_title)
        known_kb = self._all_kbs.get(matched_domain, {}) if matched_domain else {}
        kb_hit = bool(known_kb)

        # Pass 1 的领域描述透传给 Pass 2，限定提取范围
        domain_context = ""
        if matched_domain and matched_domain in self._kb_descs:
            domain_context = self._kb_descs[matched_domain]
        elif detected_desc:
            domain_context = detected_desc

        # ── Pass 2 ─────────────────────────────────────────────────────────
        raw_terms = self._extract_terms(asr_text, meta_title, context_guidance, domain_context)
        logger.info(
            "Pass 2: 提取术语 count=%s sample=%s",
            len(raw_terms), raw_terms[:8],
            layer="ENGINES", component="GlossaryEngine",
        )

        # ── Pass 3 ─────────────────────────────────────────────────────────
        result = self._translate_terms(raw_terms, known_kb, target_lang, meta_title, domain_context)

        # 补充：KB 中出现在 ASR 原文中的词条（Pass 2 可能漏提取）
        # result_lower_keys 用于大小写不敏感的去重检查，避免同词条以不同大小写重复注入
        asr_lower = asr_text.lower()
        result_lower_keys = {rk.lower() for rk in result}
        for k, v in known_kb.items():
            if k.lower() in asr_lower and k.lower() not in result_lower_keys:
                result[k] = v
                result_lower_keys.add(k.lower())

        # ── 领域 / 描述 记录 ──────────────────────────────────────────────
        if matched_domain:
            final_domain = matched_domain
        elif detected_desc:
            # 从描述前 4 词衍生新域 slug，以便 save_terms 可以创建新 KB 文件
            final_domain = self._normalize_domain(detected_desc)
        else:
            final_domain = None

        self._active_domain = final_domain
        self._detected_desc = detected_desc
        self._kb_was_relevant = kb_hit

        logger.info(
            "名词对照表生成完成 domain=%s kb_hit=%s terms=%s",
            final_domain or "unknown",
            len(known_kb) if kb_hit else 0,
            len(result),
            layer="ENGINES", component="GlossaryEngine",
        )
        return result

    # ── 日志摘要 ───────────────────────────────────────────────────────────

    def _format_infer_result_summary(
        self, result: object, *, args: tuple, kwargs: dict
    ) -> str:
        if isinstance(result, dict):
            return (
                f"result_glossary(domain={self._active_domain or 'unknown'}, "
                f"terms={len(result)}, kb_hit={self._kb_was_relevant})"
            )
        return super()._format_infer_result_summary(result, args=args, kwargs=kwargs)
