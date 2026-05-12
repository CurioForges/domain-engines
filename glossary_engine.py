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
        star_citizen.json / blender.json / ...

    JSON 格式：
        {
          "domain": "star_citizen",
          "description": "Star Citizen space simulator — ...",
          "terms": { "原文": "译文", ... }
        }

    生命周期：
      _load_impl     → 连接 Ollama，扫描目录加载所有 *.json KB 文件
      _detect_domain → Pass 1：LLM 从描述列表分类领域（轻量调用）
      _infer_impl    → Pass 2：注入 KB 后提取术语 + 输出领域标签
      save_terms     → 保存到 active_domain 对应文件（不存在则新建）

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

    _DEFAULT_KB_DIR = Path("data/knowledge")
    _KB_WRITE_LOCK: threading.Lock = threading.Lock()

    def __init__(self, kb_dir: str | Path | None = None) -> None:
        super().__init__()
        self._kb_dir: Path = Path(kb_dir) if kb_dir else self._DEFAULT_KB_DIR
        self._all_kbs: dict[str, dict[str, str]] = {}  # domain → {term: translation}
        self._kb_descs: dict[str, str] = {}             # domain → description (only domains with descriptions are classified)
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

    def _load_all_kbs(self) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
        """扫描 KB 目录，返回 (terms_map, desc_map)。

        terms_map : {domain_slug: {term: translation}} — 所有 KB
        desc_map  : {domain_slug: description} — 仅含 description 字段的 KB，用于 Pass 1 分类
        """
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
                    layer="ENGINE", component="GlossaryEngine",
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
                layer="ENGINE", component="GlossaryEngine",
            )
            return
        if not new_terms:
            return

        path = self._kb_dir / f"{target}.json"
        with GlossaryEngine._KB_WRITE_LOCK:
            existing_terms, meta = self._load_single_kb(path)
            merged = {**new_terms, **existing_terms}  # existing wins — never overwrite curated entries

            out: dict = {}
            out["domain"] = meta.get("domain") or target  # 始终写入，新建文件时用 target slug
            if desc := meta.get("description"):
                out["description"] = desc
            out["terms"] = merged

            self._kb_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
            self._all_kbs[target] = merged
            net_new = len(merged) - len(existing_terms)

        logger.info(
            "KB 已更新 domain=%s net_new=%s total=%s path=%s",
            target, net_new, len(merged), path.name,
            layer="ENGINE", component="GlossaryEngine",
        )

    # ── 领域检测 Pass 1 ────────────────────────────────────────────────────

    def _detect_domain(self, asr_text: str, meta_title: str = "") -> str | None:
        """Pass 1：轻量 LLM 调用，从 KB 描述列表中分类领域。

        只有带 description 字段的 KB 才参与分类。
        Returns domain slug (已知领域) 或 None（无匹配 / 无可用 KB）。
        """
        if not self._kb_descs:
            return None

        domain_list = "\n".join(
            f"- {slug}: {desc}" for slug, desc in self._kb_descs.items()
        )
        excerpt = asr_text[:600]

        user_lines = [
            "Available domains:",
            domain_list,
            "",
            "Reply with exactly one domain slug from the list above, or NONE.",
            "No explanation.",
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
                    "Reply with exactly one domain slug from the list, or NONE."
                ),
            },
            {"role": "user", "content": "\n".join(user_lines)},
        ]

        try:
            raw: str = super()._infer_impl(messages, temperature=0.0, num_ctx=2048) # type: ignore
        except Exception as exc:
            logger.warning(
                "领域检测 Pass 1 失败，跳过 KB 注入 err=%s", exc,
                layer="ENGINE", component="GlossaryEngine",
            )
            return None

        slug = raw.strip().splitlines()[0].strip().lower()
        slug = re.sub(r"[^a-z0-9_]", "", slug)

        if not slug or slug == "none":
            logger.info("Pass 1: 未匹配到已知领域", layer="ENGINE", component="GlossaryEngine")
            return None

        if slug in self._kb_descs:
            logger.info("Pass 1: 领域匹配 domain=%s", slug, layer="ENGINE", component="GlossaryEngine")
            return slug

        logger.info(
            "Pass 1: LLM 返回未知 slug=%s，忽略", slug,
            layer="ENGINE", component="GlossaryEngine",
        )
        return None

    @staticmethod
    def _normalize_domain(raw: str) -> str:
        """把 LLM 输出的领域名规范化为合法文件名 slug。"""
        slug = re.sub(r"[^\w\s-]", "", raw.lower().strip())
        slug = re.sub(r"[\s_-]+", "_", slug).strip("_")
        return slug[:40] or "general"

    # ── 生命周期 ───────────────────────────────────────────────────────────

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        super()._load_impl(device_id)
        self._all_kbs, self._kb_descs = self._load_all_kbs()
        logger.info(
            "知识库目录已加载 domains=%s classifiable=%s dir=%s",
            list(self._all_kbs.keys()),
            list(self._kb_descs.keys()),
            self._kb_dir,
            layer="ENGINE", component="GlossaryEngine",
        )

    def _release_resources(self) -> None:
        self._all_kbs = {}
        self._kb_descs = {}
        self._active_domain = None
        self._kb_was_relevant = False
        super()._release_resources()

    # ── 推理 Pass 2 ────────────────────────────────────────────────────────

    def _infer_impl(  # type: ignore[override]
        self,
        *,
        asr_text: str,
        target_lang: str,
        meta_title: str = "",
        context_guidance: str = "",
    ) -> dict[str, str]:
        """两次 LLM 调用生成名词对照表。

        Pass 1 (_detect_domain): 领域分类 → 确定注入哪个 KB
        Pass 2 (本方法主体):     术语提取 + 领域标签输出

        Returns:
            {原文术语: 译文术语}
        """
        # Pass 1
        matched_domain = self._detect_domain(asr_text, meta_title)
        known = self._all_kbs.get(matched_domain, {}) if matched_domain else {}
        kb_hit = bool(known)

        # Pass 2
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

        raw: str = super()._infer_impl(messages) # type: ignore
        extracted, detected_domain = self._parse_raw(raw)

        # 领域优先级：Pass 1 命中 > Pass 2 LLM 检测 > None
        if matched_domain:
            final_domain = matched_domain
        elif detected_domain:
            final_domain = self._normalize_domain(detected_domain)
        else:
            final_domain = None

        self._active_domain = final_domain
        self._kb_was_relevant = kb_hit

        # known wins — KB translations take priority over LLM re-extraction
        result = {**extracted, **known} if kb_hit else extracted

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
