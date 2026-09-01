"""语义无损切分预测器 —— 基于 spaCy 依存句法分析。
(自 src/engines/split_predictor.py 移植,业务逻辑零改动;模型根目录硬编码
checkpoints/——对齐旧 config.toml [models] 生产实值,纯引擎不够 config。)

当 ASR 产出的片段超过 max_duration 且无句终标点时，
利用 POS + DEP 标签评估每个词边界的"切分安全分数"，
选择语法耦合度最低的位置切断，避免在冠词-名词、
助动词-实义动词、介词-宾语等紧密结构中间断句。

依赖：spacy >= 3.7（可选）。如果不可用则由调用方回退到
_FUNC_WORDS 黑名单方式。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from atelier_core.core import logger
from ..base import models_dir

# ---------------------------------------------------------------------------
# 二级目录名（模型根目录由 config.toml [models].models_dir 决定）
# ---------------------------------------------------------------------------
_SPACY_SUBDIR = "spacy"

# ---------------------------------------------------------------------------
# 语言代码 → spaCy 模型名 (仅使用 sm 模型，包含 tok2vec + parser)
# ---------------------------------------------------------------------------
_LANG_TO_MODEL: dict[str, str] = {
    "en": "en_core_web_sm",
    "de": "de_core_news_sm",
    "fr": "fr_core_news_sm",
    "es": "es_core_news_sm",
    "it": "it_core_news_sm",
    "pt": "pt_core_news_sm",
    "ru": "ru_core_news_sm",
    "pl": "pl_core_news_sm",
    "nl": "nl_core_news_sm",
    "zh": "zh_core_web_sm",
    "ja": "ja_core_news_sm",
    "ko": "ko_core_news_sm",
    "uk": "uk_core_web_sm",
    "ro": "ro_core_news_sm",
    "ca": "ca_core_news_sm",
    "da": "da_core_news_sm",
    "nb": "nb_core_news_sm",
    "sv": "sv_core_news_sm",
    "el": "el_core_news_sm",
    "fi": "fi_core_news_sm",
    "hr": "hr_core_news_sm",
    "lt": "lt_core_news_sm",
    "mk": "mk_core_news_sm",
    "sl": "sl_core_news_sm",
}

# 预装模型列表（安装时下载）
PREINSTALL_LANGS = ("en", "de", "fr", "es", "it", "pt", "ru", "zh", "ja", "ko")

# ---------------------------------------------------------------------------
# 模块级缓存
# ---------------------------------------------------------------------------
_spacy_available: bool | None = None  # None=未检测
_spacy_cache: dict[str, Any | None] = {}  # lang -> nlp | None


def _check_spacy() -> bool:
    """延迟检测 spaCy 是否可用。"""
    global _spacy_available
    if _spacy_available is None:
        try:
            import spacy  # noqa: F401
            _spacy_available = True
        except ImportError:
            _spacy_available = False
            logger.warning(
                "spaCy 未安装，切分预测器不可用，将回退到功能词黑名单",
                layer="MODEL", component="SplitPredictor",
            )
    return _spacy_available


def _load_model(lang: str) -> Any | None:
    """从 <models_dir>/spacy/<model_name> 加载并缓存指定语言的 spaCy 模型。"""
    if lang in _spacy_cache:
        return _spacy_cache[lang]

    model_name = _LANG_TO_MODEL.get(lang)
    if model_name is None:
        logger.debug(
            "语言 %s 无对应 spaCy 模型，跳过", lang,
            layer="MODEL", component="SplitPredictor",
        )
        _spacy_cache[lang] = None
        return None

    local_model_path = models_dir() / _SPACY_SUBDIR / model_name

    if not local_model_path.exists():
        logger.warning(
            "spaCy 模型 %s 未找到，请运行 preload_models() 下载", model_name,
            layer="MODEL", component="SplitPredictor",
        )
        _spacy_cache[lang] = None
        return None

    try:
        import spacy
        nlp = spacy.load(str(local_model_path))
        _spacy_cache[lang] = nlp
        logger.info(
            "已加载 spaCy 模型: %s", model_name,
            layer="MODEL", component="SplitPredictor",
        )
        return nlp
    except Exception as exc:
        logger.warning(
            "spaCy 模型 %s 加载失败: %s", model_name, exc,
            layer="MODEL", component="SplitPredictor",
        )
        _spacy_cache[lang] = None
        return None


def preload_models(langs: tuple[str, ...] = PREINSTALL_LANGS) -> None:
    """下载缺失的 spaCy 模型到 checkpoints/spacy/ 并预热缓存。"""
    if not _check_spacy():
        return

    import spacy
    import subprocess
    import sys

    spacy_dir = models_dir() / _SPACY_SUBDIR
    spacy_dir.mkdir(parents=True, exist_ok=True)

    for lang in langs:
        model_name = _LANG_TO_MODEL.get(lang)
        if model_name is None:
            continue
        local_model_path = spacy_dir / model_name
        if not local_model_path.exists():
            logger.info(
                "下载 spaCy 模型: %s → %s", model_name, local_model_path,
                layer="MODEL", component="SplitPredictor",
            )
            try:
                subprocess.check_call(
                    [sys.executable, "-m", "spacy", "download", model_name],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                nlp = spacy.load(model_name)
                nlp.to_disk(str(local_model_path))
                logger.info(
                    "已保存 spaCy 模型: %s → %s", model_name, local_model_path,
                    layer="MODEL", component="SplitPredictor",
                )
            except Exception as exc:
                logger.warning(
                    "spaCy 模型 %s 下载失败: %s", model_name, exc,
                    layer="MODEL", component="SplitPredictor",
                )
                continue
        if lang not in _spacy_cache:
            _load_model(lang)


# ---------------------------------------------------------------------------
# Token 对齐：spaCy tokens ↔ WhisperX words
# ---------------------------------------------------------------------------


def _build_alignment(
    doc: Any,
    words: list[dict],
    joined_text: str,
    word_char_spans: list[tuple[int, int]],
) -> list[int]:
    """将每个 spaCy token 映射到对应的 WhisperX word 索引。

    使用字符偏移量计算最大重叠，处理分词差异
    （如 spaCy 将 "Hello," 拆为 ["Hello", ","]）。
    """
    n_words = len(words)
    align: list[int] = []

    for token in doc:
        tk_start = token.idx
        tk_end = token.idx + len(token.text)

        best_idx = 0
        best_overlap = 0
        for wi, (ws, we) in enumerate(word_char_spans):
            overlap = max(0, min(tk_end, we) - max(tk_start, ws))
            if overlap > best_overlap:
                best_overlap = overlap
                best_idx = wi

        # 安全边界
        align.append(min(best_idx, n_words - 1))

    return align


# ---------------------------------------------------------------------------
# 评分规则
# ---------------------------------------------------------------------------

# 关系代词（用于 P3 规则）
_REL_PRONOUNS = frozenset({"which", "who", "whom", "whose", "that", "where", "when"})


def _score_promotion(right_tokens: list, all_right_indices: set[int]) -> float:
    """计算提升分数（好的切分点）。返回最高提升值。"""
    if not right_tokens:
        return 0.0

    first_right = right_tokens[0]
    score = 0.0

    # P1: 并列连词 (CCONJ)
    if first_right.pos_ == "CCONJ" and first_right.dep_ in {"cc", "conj"}:
        score = max(score, 0.8)

    # P2: 从属连词 (SCONJ) / 标记词
    if first_right.pos_ == "SCONJ" or first_right.dep_ == "mark":
        score = max(score, 0.7)

    # P3: 关系从句引导词
    if first_right.text.lower() in _REL_PRONOUNS and first_right.dep_ in {
        "relcl", "nsubj", "dobj", "pobj", "attr",
    }:
        score = max(score, 0.6)

    # P4: 状语从句起始
    if first_right.dep_ == "advcl" or (
        first_right.dep_ == "mark"
        and first_right.head.dep_ == "advcl"
    ):
        score = max(score, 0.6)

    # P5: 完整介词短语（介词 + 其宾语子树全在右侧）
    if first_right.pos_ == "ADP":
        subtree_indices = {t.i for t in first_right.subtree}
        if subtree_indices <= all_right_indices:
            score = max(score, 0.4)

    # P7: 第二个主动词 / ROOT
    if first_right.dep_ == "ROOT":
        score = max(score, 0.5)
    elif first_right.pos_ == "VERB" and first_right.dep_ in {"conj", "parataxis"}:
        score = max(score, 0.5)

    return score


def _score_demotion(left_tokens: list, right_tokens: list) -> float:
    """计算惩罚分数（危险的切分点）。返回最低（最负）惩罚值。"""
    if not left_tokens or not right_tokens:
        return 0.0

    last_left = left_tokens[-1]
    first_right = right_tokens[0]
    score = 0.0

    # D1: 冠词 → 名词/形容词  (the | cat, the | big)
    if last_left.pos_ == "DET" and first_right.pos_ in {"NOUN", "PROPN", "ADJ", "NUM"}:
        score = min(score, -1.0)

    # D2: 形容词 → 名词  (big | cat)
    if (
        last_left.pos_ == "ADJ"
        and first_right.pos_ in {"NOUN", "PROPN"}
        and last_left.dep_ in {"amod", "compound"}
    ):
        score = min(score, -0.7)

    # D3: 介词 → 宾语  (in | the morning)
    if last_left.pos_ == "ADP":
        # 检查右侧首 token 是否在介词的子树中
        subtree_indices = {t.i for t in last_left.subtree}
        if first_right.i in subtree_indices:
            score = min(score, -1.0)

    # D4: 助动词 → 实义动词  (is | going, will | play)
    if last_left.pos_ == "AUX" and first_right.pos_ == "VERB":
        score = min(score, -0.9)

    # D5: 动词小品词  (give | up)
    if first_right.dep_ in {"prt", "compound:prt"}:
        score = min(score, -0.8)
    if last_left.dep_ in {"prt", "compound:prt"}:
        score = min(score, -0.8)

    # D6: 否定词  (not | going)
    if last_left.dep_ == "neg":
        score = min(score, -0.8)

    # D7: 所有格  (his | car, John's | car)
    if last_left.dep_ == "poss":
        score = min(score, -0.7)
    if last_left.pos_ == "PART" and last_left.dep_ == "case" and last_left.text == "'s":
        score = min(score, -0.7)

    # D8: 复合词  (ice | cream)
    if last_left.dep_ == "compound" and last_left.head.i == first_right.i:
        score = min(score, -0.6)
    if first_right.dep_ == "compound" and first_right.head.i == last_left.i:
        score = min(score, -0.6)

    # D9: 不定式 to + 动词/助动词  (to | play, to | be)
    if (
        last_left.text.lower() == "to"
        and last_left.pos_ in {"PART", "ADP"}
        and first_right.pos_ in {"VERB", "AUX"}
    ):
        score = min(score, -0.9)

    # D10: 介词悬挂 — 介词是 prep 依存但缺少 pobj 子节点，说明宾语被切走
    #      (working on | and teasing the progress...)
    if last_left.pos_ == "ADP" and last_left.dep_ in {"prep", "agent"}:
        has_object = any(
            child.dep_ in {"pobj", "pcomp"} for child in last_left.children
        )
        if not has_object:
            score = min(score, -0.8)

    return score


def _score_comma(left_tokens: list) -> float:
    """P6: 逗号边界提升。"""
    if left_tokens and left_tokens[-1].text.endswith(","):
        return 0.3
    return 0.0


# ---------------------------------------------------------------------------
# SplitPredictor
# ---------------------------------------------------------------------------


class SplitPredictor:
    """基于 spaCy 依存句法的切分点预测器。

    实例按语言创建，通过 ``get_predictor(lang)`` 工厂获取。
    """

    def __init__(self, nlp: Any, lang: str) -> None:
        self._nlp = nlp
        self._lang = lang

    def score_boundaries(self, words: list[dict]) -> list[float]:
        """计算每个词边界的切分安全分数。

        返回长度 ``len(words) - 1`` 的列表，
        ``scores[i]`` 表示在第 i 个词之后切分的安全度。
        范围 [-1.0, +1.0]，越高越安全。
        """
        n = len(words)
        if n <= 1:
            return []

        # 拼接文本并记录字符偏移
        parts: list[str] = []
        word_char_spans: list[tuple[int, int]] = []
        offset = 0
        for w in words:
            text = str(w.get("word", "")).strip()
            if not text:
                text = "_"
            if offset > 0:
                parts.append(" ")
                offset += 1
            start = offset
            parts.append(text)
            offset += len(text)
            word_char_spans.append((start, offset))

        joined_text = "".join(parts)

        # spaCy 解析
        try:
            doc = self._nlp(joined_text)
        except Exception:
            return [0.0] * (n - 1)

        # 对齐
        align = _build_alignment(doc, words, joined_text, word_char_spans)

        # 按 WhisperX word 索引分组 spaCy tokens
        groups: dict[int, list] = {}
        for token in doc:
            wi = align[token.i]
            groups.setdefault(wi, []).append(token)

        # 计算每个边界的分数
        scores: list[float] = []
        for i in range(n - 1):
            left_tokens = groups.get(i, [])
            right_tokens = groups.get(i + 1, [])

            # 收集右侧所有 spaCy token 的索引（用于 P5 完整 PP 检查）
            all_right_indices: set[int] = set()
            for wi in range(i + 1, n):
                for t in groups.get(wi, []):
                    all_right_indices.add(t.i)

            promo = _score_promotion(right_tokens, all_right_indices)
            demo = _score_demotion(left_tokens, right_tokens)
            comma = _score_comma(left_tokens)

            raw = promo + demo + comma
            scores.append(max(-1.0, min(1.0, raw)))

        return scores

    def best_split_index(self, words: list[dict], min_keep: int) -> int | None:
        """在 words 中找到最佳切分位置（切分在第 i 个词之后）。

        Args:
            words: WhisperX word token 列表。
            min_keep: 第一个片段最少保留的词数。

        Returns:
            最佳切分位置索引，或 None 表示所有位置都不理想。
        """
        scores = self.score_boundaries(words)
        if not scores:
            return None

        # 搜索范围：至少保留 min_keep 个词，且至少留 1 个词给下一段
        candidates = [
            (s, i) for i, s in enumerate(scores)
            if i >= min_keep - 1 and i < len(words) - 1
        ]

        if not candidates:
            return None

        # 选最高分；同分时优先靠后（更长的第一段）
        best_score, best_idx = max(candidates, key=lambda x: (x[0], x[1]))

        # 所有位置都非常差时，返回 None 让调用方回退
        if best_score < -0.5:
            return None

        return best_idx

    def cjk_split_char_pos(self, text: str, min_keep_ratio: float = 1 / 3) -> int | None:
        """CJK 专用：用 spaCy 自身分词（jieba）解析自然文本，返回最佳切分字符位置。

        与 best_split_index 的区别：直接对原始 CJK 文本做 nlp()，以 spaCy token
        为"词"单元传入 score_boundaries，切点定位精确到原文字符偏移，避免逐字
        空格拼接带来的分词失真。
        """
        doc = self._nlp(text)
        tokens = [t for t in doc if t.text.strip()]
        if len(tokens) < 2:
            return None
        words = [{"word": t.text} for t in tokens]
        min_keep = max(1, int(len(tokens) * min_keep_ratio))
        cut_idx = self.best_split_index(words, min_keep)
        if cut_idx is None or cut_idx >= len(tokens):
            return None
        tok = tokens[cut_idx]
        return tok.idx + len(tok.text)


# ---------------------------------------------------------------------------
# 工厂函数
# ---------------------------------------------------------------------------


def get_predictor(lang: str) -> SplitPredictor | None:
    """获取指定语言的切分预测器（带缓存）。

    如果 spaCy 不可用或语言模型加载失败，返回 None。
    """
    if not _check_spacy():
        return None

    nlp = _load_model(lang)
    if nlp is None:
        return None

    return SplitPredictor(nlp, lang)
