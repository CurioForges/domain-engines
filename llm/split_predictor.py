"""语义无损切分预测器 —— 基于 spaCy 依存句法分析。CPU 轻引擎 ``SplitPredictorEngine``。
(自 src/engines/split_predictor.py 移植;2026-09-27 按铁律 5「引擎按设备分级,一律不常驻」封装为
CPU_ONLY 引擎类——此前 spaCy 模型存进模块级 ``_spacy_cache`` 永不释放。打分逻辑零改动。)

当 ASR 产出的片段过长且无句终标点时,利用 POS + DEP 标签评估每个词边界的"切分安全分数",
选择语法耦合度最低的位置切断,避免在冠词-名词、助动词-实义动词、介词-宾语等紧密结构中间断句。

用法::

    if SplitPredictorEngine.supports(lang):          # 纯文件检查,不载模型
        with SplitPredictorEngine(lang) as sp:
            scores = sp.score_boundaries(words)

依赖 spacy >= 3.7 + ``<models_dir>/spacy/<模型名>``;不支持的语种由调用方回退(不打分)。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..base import BaseModel, models_dir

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
    """基于 spaCy 依存句法的切分点预测器(纯逻辑,持有传入的 nlp;由 SplitPredictorEngine 在子进程内构造)。"""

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
# 引擎
# ---------------------------------------------------------------------------


class SplitPredictorEngine(BaseModel):
    """spaCy 依存句法切分打分。CPU 推理,子进程屏蔽 GPU;一个 with 内多次打分复用一次载入,用完即释放。
    
    接口地址：engines.SplitPredictorEngine
    
    输入（data 为 JSON 对象）：
      init：构造参数对象，可省略。
      kwargs：推理参数对象，按下方参数填写。
      args：位置参数数组，可省略；与 kwargs 对应同一套推理参数，不重复填写。
    
    构造参数（data.init）：
      lang：str；必填。
    
    推理参数（data.kwargs）：
      words：list[dict]；必填。
    
    返回值：
      list[float]
      普通值直接返回；图像、数组和张量返回引擎域文件引用，可传给后续引擎还原。
    
    执行约定：
      本域内串行完成加载、推理和资源释放；失败返回 execution_failed。
      call_id 可选，用于业务调用去重与取消；不传时采用内核 message_id。
      job_id、attempt、step 为可选审计字段。模型依赖与权重在实际调用时检查。
    """

    ENV = 'hf4-media'

    CPU_ONLY = True
    RAM_GB = 0.5                 # 实测子进程峰值 RSS 0.48G(en_core_web_sm,10 窗×60 词)

    def __init__(self, lang: str) -> None:
        super().__init__()
        self.lang = lang

    @staticmethod
    def _model_path(lang: str) -> Path | None:
        name = _LANG_TO_MODEL.get(lang)
        return models_dir() / _SPACY_SUBDIR / name if name else None

    @classmethod
    def supports(cls, lang: str) -> bool:
        """该语种能否打分:spaCy 已安装 + 本地有对应 sm 模型。纯检查,不载模型、不留状态。"""
        import importlib.util
        p = cls._model_path(lang)
        return bool(p is not None and p.exists() and importlib.util.find_spec("spacy") is not None)

    def _describe_model(self) -> str:
        return _LANG_TO_MODEL.get(self.lang, f"spacy:{self.lang}")

    def _load_impl(self, device_id: str | None = None) -> None:
        p = self._model_path(self.lang)
        if p is None or not p.exists():             # 调用方应先 supports();到这里=前置条件缺失,显式失败
            raise RuntimeError(f"语种 {self.lang} 无本地 spaCy 模型({p}),请先确认 supports(lang)")
        import spacy
        self.model = SplitPredictor(spacy.load(str(p)), self.lang)
        self._model_source = str(p)

    def score_boundaries(self, words: list[dict]) -> list[float]:
        """``scores[i]`` = 第 i 词之后切分的安全度,长度 ``len(words)-1``,范围 [-1, +1],越高越安全。"""
        return self.infer(words=words)

    def _infer_impl(self, words: list[dict]) -> list[float]:  # type: ignore[override]
        if self.model is None:
            raise RuntimeError("SplitPredictorEngine 未加载(请在 with 内调用)")
        return self.model.score_boundaries(words)
