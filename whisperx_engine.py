import contextlib
import re
from pathlib import Path
from typing import Any, Iterator, List, Optional, Union

import torch

from .base import BaseModel
from src.common import logger


_PUNCT_SPACE_RE = re.compile(r"\s+([,.!?;:。，！？；：])")

# 功能词集合：切分时不应让这些词成为片段的最后一个词，
# 因为它们语法上必须连接后面的内容。
_FUNC_WORDS = frozenset({
    # 冠词
    "a", "an", "the",
    # 介词
    "to", "of", "in", "for", "with", "at", "by", "from", "on", "into",
    "through", "during", "before", "after", "above", "below", "between",
    "under", "about", "against", "over",
    # 连词
    "and", "but", "or", "nor", "so", "yet",
    # 助动词 / 系动词
    "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had",
    "do", "does", "did",
    "will", "would", "could", "should", "shall", "might", "may", "can",
    # 指示词 / 限定词
    "this", "that", "these", "those",
    "my", "your", "his", "her", "its", "our", "their",
    # 关系代词 / 从属连词
    "who", "which", "whom", "whose",
    "if", "whether", "because", "since", "while", "although", "though",
    "when", "where", "how", "what",
    # 其他常见不宜断尾的词
    "not", "no", "very", "just", "also", "some", "any", "each", "every",
})


def _join_words(words: list[dict]) -> str:
    """将 word token 列表拼回可读文本。

    WhisperX word token 可能带前缀空格（" Hello"）也可能不带（"Hello"），
    统一 strip 后用空格连接，再去掉标点前的多余空格。
    """
    raw = " ".join(w.get("word", "").strip() for w in words if w.get("word", "").strip())
    return _PUNCT_SPACE_RE.sub(r"\1", raw).strip()


@contextlib.contextmanager
def _silence_torch_hub_cache_hit_message() -> Iterator[None]:
    """关掉 torch.hub 命中本地缓存时写的 stderr：\"Using cache found in ...\"。"""
    import torch.hub as _thub

    _orig = _thub._get_cache_or_reload

    def _quiet(
        github,
        force_reload,
        trust_repo,
        calling_fn,
        verbose=True,
        skip_validation=False,
    ):
        return _orig(
            github,
            force_reload,
            trust_repo,
            calling_fn,
            verbose=False,
            skip_validation=skip_validation,
        )

    _thub._get_cache_or_reload = _quiet
    try:
        yield
    finally:
        _thub._get_cache_or_reload = _orig


class WhisperXEngine(BaseModel):
    """WhisperX 语音识别引擎 - Whisper large-v3
    
    完全由引擎控制：
    - 模型选择 (large-v3)
    - 推理参数（语言、对齐等）
    - 设备管理（自动选最优GPU）
    
    用户只需：传入音频 → 获取转写文本与时间戳
    """

    _MODEL_NAME = "large-v3"
    _COMPUTE_TYPE = "float32"  # float16 更快但精度略低，float32 用于最高质量

    _INFERENCE_PARAMS = {
        # 维持较稳健的束搜索，避免过度探索导致重复坍缩。
        "beam_size": 8,
        # 仅 0.0：全程贪心解码，避免高温采样把专名/型号听写成近音错词
        "temperature": [0.0],
        # 拉长音（prolonged phoneme）会产生重复 token 导致压缩比偏高；
        # 2.4 覆盖正常拉长音范围，真实重复刷屏通常 >2.5 仍会被过滤。
        "compression_ratio_threshold": 2.4,
        # 输入为 Demucs 分离后的纯人声，噪底低，Whisper 对弱人声仍可能给出高
        # no_speech 概率导致整段丢弃。降低至 0.35 保留更多边界模糊段。
        "log_prob_threshold": -1.0,
        "no_speech_threshold": 0.35,
        # 说话人句间自然停顿可达 1-2s；原值 1.0s 会误触幻觉防护丢弃含停顿的段。
        "hallucination_silence_threshold": 2.0,
        # 对解码重复做轻度约束，保留真实重复但抑制异常长连刷。
        "repetition_penalty": 1.05,
        "no_repeat_ngram_size": 3,
    }

    def __init__(self, device_id: Optional[int] = None):
        """初始化语音识别引擎。

        Args:
            device_id: GPU 设备 ID（None=自动最优, 0=GPU0, 1=GPU1, -1=CPU）
        """
        super().__init__()
        self.model_name = self._MODEL_NAME
        self._align_cache: dict[str, Any] = {}  # {language_code: (align_model, align_metadata)}

        if device_id is not None:
            if device_id >= 0:
                self.device = f"cuda:{device_id}"
            else:
                self.device = "cpu"

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        """加载 WhisperX 模型资源。

        按基类规则，必须：
        1. 将模型实例赋值给 self.model
        2. 将模型移动到指定设备
        3. 将模型设为 eval 模式
        """
        import whisperx

        local_device = device_id if device_id is not None else self.device

        # 解析设备类型和索引（"cuda:1" → device="cuda", device_index=1）
        if "cuda" in local_device:
            local_device_type = "cuda"
            local_device_index = int(local_device.split(":")[-1]) if ":" in local_device else 0
        else:
            local_device_type = "cpu"
            local_device_index = 0

        with _silence_torch_hub_cache_hit_message():
            self.model = whisperx.load_model(
                self._MODEL_NAME,
                device=local_device_type,
                device_index=local_device_index,
                compute_type=self._COMPUTE_TYPE,
                vad_method="silero",
                # 输入已经是 Demucs 分离后的纯人声轨，无背景音乐干扰。
                # onset/offset 降低以减少漏检（默认 0.500/0.363 对弱人声过于激进）。
                vad_options={"vad_onset": 0.1, "vad_offset": 0.1},
                asr_options={
                    "beam_size": self._INFERENCE_PARAMS["beam_size"],
                    "temperatures": self._INFERENCE_PARAMS["temperature"],
                    "compression_ratio_threshold": self._INFERENCE_PARAMS["compression_ratio_threshold"],
                    "log_prob_threshold": self._INFERENCE_PARAMS["log_prob_threshold"],
                    "no_speech_threshold": self._INFERENCE_PARAMS["no_speech_threshold"],
                    "hallucination_silence_threshold": self._INFERENCE_PARAMS["hallucination_silence_threshold"],
                    "repetition_penalty": self._INFERENCE_PARAMS["repetition_penalty"],
                    "no_repeat_ngram_size": self._INFERENCE_PARAMS["no_repeat_ngram_size"],
                },
            )

        self._loaded_device = local_device
        self._model_source = str(self._MODEL_NAME)
        self._model_cache_path = str(Path("checkpoints/hf_cache").resolve())

    # ── 预切割阈值：超过此时长才做静音分块，避免短音频增加无谓开销 ──────────
    _CHUNK_THRESHOLD_SEC: float = 90.0
    _CHUNK_MAX_SEC: float = 90.0
    _CHUNK_SILENCE_DB: float = -38.0
    _CHUNK_MIN_SILENCE_SEC: float = 2
    _WHISPERX_SR: int = 16000

    @staticmethod
    def _split_audio_on_silence(
        audio: "Any",
        sr: int,
        *,
        max_chunk_sec: float = 90.0,
        silence_db: float = -38.0,
        min_silence_sec: float = 1.2,
    ) -> list[tuple[int, int]]:
        """按静音边界切割音频数组，返回 (start_sample, end_sample) 列表。

        超过 max_chunk_sec 时在最近静音中点强制截断；找不到候选点则硬切。
        """
        import numpy as np

        total = len(audio)
        frame_samples = int(sr * 0.02)   # 20ms 帧
        hop_samples = int(sr * 0.01)     # 10ms 步长
        n_frames = max(1, (total - frame_samples) // hop_samples + 1)

        rms = np.array([
            np.sqrt(np.mean(audio[i * hop_samples: i * hop_samples + frame_samples] ** 2) + 1e-12)
            for i in range(n_frames)
        ])
        rms_db = 20.0 * np.log10(rms)
        is_silence = rms_db < silence_db

        # 找所有满足最小时长的静音段中点（候选切割点，单位 sample）
        min_silence_frames = max(1, int(min_silence_sec * sr / hop_samples))
        candidates: list[int] = []
        i = 0
        while i < n_frames:
            if is_silence[i]:
                j = i
                while j < n_frames and is_silence[j]:
                    j += 1
                if j - i >= min_silence_frames:
                    candidates.append((i + (j - i) // 2) * hop_samples)
                i = j
            else:
                i += 1

        # 贪心分段：每段不超过 max_chunk_sec，只在静音候选点切
        # 窗口内无候选点 → 延伸到下一个候选点；全程无候选点 → 整段保留
        max_chunk_samples = int(max_chunk_sec * sr)
        segments: list[tuple[int, int]] = []
        seg_start = 0
        while seg_start < total:
            seg_end = min(seg_start + max_chunk_samples, total)
            if seg_end >= total:
                segments.append((seg_start, total))
                break
            # 优先在窗口内找最后一个候选点
            best_cut = next(
                (c for c in reversed(candidates) if seg_start < c <= seg_end),
                None,
            )
            if best_cut is None:
                # 窗口内无静音，延伸到后续第一个候选点
                best_cut = next((c for c in candidates if c > seg_end), None)
            if best_cut is None:
                # 剩余音频无静音段，整体作为最后一块
                segments.append((seg_start, total))
                break
            segments.append((seg_start, best_cut))
            seg_start = best_cut

        return segments or [(0, total)]

    def _infer_impl(
        self,
        input_data: Union[str, Path],
        language: Optional[str] = None,
    ) -> dict:
        """执行 WhisperX 语音识别推理（含预切割）。

        按基类规则，必须保持无状态：
        - 禁止修改 self.xxx 属性
        - 仅使用局部变量存储中间结果
        - 通过参数接收输入，通过 return 返回结果

        Returns:
            dict，包含：
            - text: 转写文本
            - segments: 句级段落列表，每项包含 start, end, text, words
        """
        import whisperx

        local_audio_path = Path(input_data)
        if not local_audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {local_audio_path}")

        local_device = self._loaded_device
        local_audio = whisperx.load_audio(str(local_audio_path))

        # 预切割：长音频先按静音分块再逐块识别，短音频直接整段处理
        total_sec = len(local_audio) / self._WHISPERX_SR
        if total_sec > self._CHUNK_THRESHOLD_SEC:
            chunks = self._split_audio_on_silence(
                local_audio,
                self._WHISPERX_SR,
                max_chunk_sec=self._CHUNK_MAX_SEC,
                silence_db=self._CHUNK_SILENCE_DB,
                min_silence_sec=self._CHUNK_MIN_SILENCE_SEC,
            )
        else:
            chunks = [(0, len(local_audio))]

        # 若调用方指定语言则固定使用，否则由 WhisperX 自动检测
        forced_language: str | None = language if language else None

        raw_segments: list[dict] = []
        for chunk_start, chunk_end in chunks:
            chunk_audio = local_audio[chunk_start:chunk_end]
            offset_sec = chunk_start / self._WHISPERX_SR

            transcribe_kwargs: dict = {}
            if forced_language:
                transcribe_kwargs["language"] = forced_language
            chunk_transcribed = self.model.transcribe(chunk_audio, **transcribe_kwargs)

            # 转写结果中取实际语言（自动检测时由模型填入）
            detected_lang = str(chunk_transcribed.get("language") or "en")

            # 尝试加载 alignment 模型；不可用时降级为 Whisper 原始时间戳
            align_ok = True
            if detected_lang not in self._align_cache:
                try:
                    self._align_cache[detected_lang] = whisperx.load_align_model(
                        language_code=detected_lang,
                        device=local_device,
                    )
                except Exception as exc:
                    logger.warning(
                        "alignment 模型不可用 lang=%s err=%s — 降级为原始时间戳",
                        detected_lang, exc,
                        layer="MODEL", component="WhisperXEngine",
                    )
                    self._align_cache[detected_lang] = None
            if self._align_cache[detected_lang] is None:
                align_ok = False

            if align_ok:
                align_model, align_metadata = self._align_cache[detected_lang]
                chunk_aligned = whisperx.align(
                    chunk_transcribed["segments"],
                    align_model,
                    align_metadata,
                    chunk_audio,
                    device=local_device,
                )
                aligned_segments = chunk_aligned["segments"]
            else:
                # 降级：直接使用 Whisper 原始 segment 时间戳
                aligned_segments = chunk_transcribed["segments"]

            # 把 chunk 内相对时间戳偏移为全局时间戳
            for seg in aligned_segments:
                seg["start"] = float(seg.get("start") or 0) + offset_sec
                seg["end"]   = float(seg.get("end")   or 0) + offset_sec
                for w in seg.get("words", []):
                    if w.get("start") is not None:
                        w["start"] = float(w["start"]) + offset_sec
                    if w.get("end") is not None:
                        w["end"] = float(w["end"]) + offset_sec
                raw_segments.append(seg)

        local_segments = []
        for seg in raw_segments:
            local_seg_words = []
            for w in seg.get("words", []):
                local_seg_words.append({
                    "word":  w.get("word", ""),
                    "start": w.get("start"),
                    "end":   w.get("end"),
                })
            self._interpolate_missing_timestamps(
                local_seg_words, seg.get("start", 0), seg.get("end", 0)
            )
            local_segments.append({
                "start": seg.get("start", 0),
                "end":   seg.get("end", 0),
                "text":  seg.get("text", ""),
                "words": local_seg_words,
            })

        local_segments = self._split_multi_sentence_segments(
            local_segments, language=forced_language or "en"
        )
        local_text = " ".join(s["text"] for s in local_segments)

        return {
            "text": local_text.strip(),
            "segments": local_segments,
        }

    @staticmethod
    def _split_multi_sentence_segments(
        segments: list[dict],
        *,
        max_duration: float = 15.0,
        language: str = "en",
    ) -> list[dict]:
        """保留 WhisperX 原始句级边界，修复语义断裂的边界，对超长 segment 内部拆分。

        Phase 1: 检查相邻 segment 接合处的语义完整性，若边界得分过低则合并。
        Phase 2: 对超过 max_duration 的 segment 使用依存句法预测器拆分。
        无 word 列表的 segment 原样保留。
        """
        _BAD_BOUNDARY = -0.5

        predictor = None
        try:
            from .split_predictor import get_predictor
            predictor = get_predictor(language)
        except Exception:
            pass

        def _make_seg(w_list: list[dict]) -> dict:
            return {
                "start": float(w_list[0].get("start") or 0),
                "end":   float(w_list[-1].get("end") or 0),
                "text":  _join_words(w_list),
                "words": list(w_list),
            }

        # ── Phase 1: 修复语义断裂的边界 ──────────────────────────────
        repaired: list[dict] = []
        for seg in segments:
            words = list(seg.get("words") or [])
            if not words:
                repaired.append(seg)
                continue

            if repaired:
                prev = repaired[-1]
                prev_words = list(prev.get("words") or [])
                # 拖尾省略号 + 短间隔：说话人迟疑/拉长音后停顿再续，两段属于同一句。
                # 4.0s 覆盖说话人停顿思考的情形（"Chapter 1... [3.5s] playthrough they did"）。
                # 合并时去掉省略号——它是迟疑音的转写标记，保留会干扰翻译模型。
                if (prev_words
                        and prev.get("text", "").rstrip().endswith("...")
                        and float(seg.get("start") or 0) - float(prev.get("end") or 0) < 4.0):
                    last_w = {**prev_words[-1], "word": prev_words[-1].get("word", "").rstrip(".")}
                    repaired[-1] = _make_seg(prev_words[:-1] + [last_w] + words)
                    continue

                # 句末无终止标点 + 短间隔：WhisperX 在句中切了一刀，下段是同句的延续。
                # 正常句子几乎都以 . ? ! 结尾；缺标点说明当前段是不完整的。
                _prev_tail = prev.get("text", "").rstrip()
                if (prev_words
                        and _prev_tail
                        and _prev_tail[-1] not in ".?!"
                        and float(seg.get("start") or 0) - float(prev.get("end") or 0) < 3.0):
                    repaired[-1] = _make_seg(prev_words + words)
                    continue

                # 检查与前一个有词 segment 的接合处（需要预测器）
                if predictor is not None and prev_words:
                    combined = prev_words + words
                    scores = predictor.score_boundaries(combined)
                    junc = len(prev_words) - 1
                    if junc < len(scores) and scores[junc] < _BAD_BOUNDARY:
                        repaired[-1] = _make_seg(combined)
                        continue

            repaired.append(seg)

        # ── Phase 2: 拆分超长 segment ────────────────────────────────
        result: list[dict] = []
        for seg in repaired:
            words = list(seg.get("words") or [])
            if not words:
                result.append(seg)
                continue

            seg_dur = float(words[-1].get("end") or 0) - float(words[0].get("start") or 0)
            if seg_dur < max_duration:
                result.append(seg)
                continue

            buf: list[dict] = []
            for w in words:
                buf.append(w)
                buf_dur = float(buf[-1].get("end") or 0) - float(buf[0].get("start") or 0)

                if buf_dur >= max_duration:
                    min_keep = max(1, len(buf) // 3)
                    cut_idx: int | None = None

                    if predictor is not None:
                        cut_idx = predictor.best_split_index(buf, min_keep)

                    # 回退：_FUNC_WORDS 黑名单回溯
                    if cut_idx is None:
                        cut_idx = len(buf) - 1
                        for i in range(len(buf) - 1, min_keep - 1, -1):
                            w_text = str(buf[i].get("word", "")).strip().rstrip(".,!?;:").lower()
                            if w_text and w_text not in _FUNC_WORDS:
                                cut_idx = i
                                break

                    result.append(_make_seg(buf[: cut_idx + 1]))
                    buf = buf[cut_idx + 1 :]

            if buf:
                result.append(_make_seg(buf))

        # 最终清理：去除所有 word token 尾部的省略号（句内迟疑标记，对翻译无意义）
        for seg in result:
            dirty = False
            for w in seg.get("words", []):
                word = w.get("word", "")
                if word.endswith("..."):
                    w["word"] = word[:-3]
                    dirty = True
            if dirty:
                seg["text"] = _join_words(seg["words"])

        return result

    @staticmethod
    def _interpolate_missing_timestamps(
        words: list[dict],
        seg_start: float,
        seg_end: float,
    ) -> None:
        """原地填补词列表中 start/end 为 None 的项。

        对连续缺失的词块，找前后有效边界后均匀分配时间段。
        边界缺失时用 segment 的 start/end 兜底。
        """
        n = len(words)
        if n == 0:
            return

        i = 0
        while i < n:
            if words[i]["start"] is None or words[i]["end"] is None:
                # 找到连续缺失块的起止索引
                block_start = i
                while i < n and (words[i]["start"] is None or words[i]["end"] is None):
                    i += 1
                block_end = i  # 不含

                # 确定时间范围边界
                t_start = words[block_start - 1]["end"] if block_start > 0 else seg_start
                t_end = words[block_end]["start"] if block_end < n else seg_end

                # 均匀分配
                count = block_end - block_start
                slot = (t_end - t_start) / count
                for j, idx in enumerate(range(block_start, block_end)):
                    words[idx]["start"] = round(t_start + j * slot, 3)
                    words[idx]["end"] = round(t_start + (j + 1) * slot, 3)
            else:
                i += 1

    def _release_resources(self) -> None:
        """释放 WhisperX 模型资源。

        按基类规则，执行框架特定的清理操作。
        基类已处理 _is_loaded 状态标记，无需在此重置。
        """
        if self.model is not None:
            del self.model

        self._align_cache.clear()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
