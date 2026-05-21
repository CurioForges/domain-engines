import contextlib
import os
import re
from pathlib import Path
from typing import Any, Optional, Union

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
    # 推理前将音频减速至此倍率（保音高），让模型在更宽松的音素密度下识别；
    # 推理完毕后把所有时间戳乘以此值还原到原始时间轴。
    _TEMPO: float = 0.85

    _INFERENCE_PARAMS = {
        # 维持较稳健的束搜索，避免过度探索导致重复坍缩。
        "beam_size": 8,
        # 优先贪心解码（temperature=0），质量检查失败时逐级升温采样兜底，
        # 确保难以识别的音频窗口不会因贪心质量不达标而丢失内容。
        "temperature": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        # 拉长音（prolonged phoneme）会产生重复 token 导致压缩比偏高；
        # 2.4 覆盖正常拉长音范围，真实重复刷屏通常 >2.5 仍会被过滤。
        "compression_ratio_threshold": 2.4,
        # 平均对数概率阈值：极低说明模型对输出完全没有把握（通常是静音段）。
        # -1.0 是 faster-whisper 默认值，对干净人声几乎不触发。
        "log_prob_threshold": -1.0,
        # 丢弃判定：should_skip = no_speech_prob > threshold AND avg_logprob < log_prob_threshold。
        # threshold 越高越难触发丢弃（保留更多内容）；0.6 是 faster-whisper 默认值。
        # 输入已是 Demucs 分离的纯人声，no_speech 判断无意义；设 1.0 完全禁用该过滤器。
        "no_speech_threshold": 1.0,
        # 说话人句间自然停顿可达 1-2s；原值 1.0s 会误触幻觉防护丢弃含停顿的段。
        "hallucination_silence_threshold": 2.0,
        # 对解码重复做轻度约束，保留真实重复但抑制异常长连刷。
        "repetition_penalty": 1.05,
        "no_repeat_ngram_size": 3,
        # beam search 停止条件：收满 patience×beam_size 个完成路径才停止，
        # 避免真正最优路径在前 beam_size 个完成后才展开而被截断。
        "patience": 2.0,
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
        """加载 WhisperX 模型资源。"""
        import whisperx

        local_device = device_id if device_id is not None else self.device

        # 解析设备类型和索引（"cuda:1" → device="cuda", device_index=1）
        if "cuda" in local_device:
            local_device_type = "cuda"
            local_device_index = int(local_device.split(":")[-1]) if ":" in local_device else 0
        else:
            local_device_type = "cpu"
            local_device_index = 0

        with open(os.devnull, "w") as _devnull, contextlib.redirect_stdout(_devnull):
            self.model = whisperx.load_model(
                self._MODEL_NAME,
                device=local_device_type,
                device_index=local_device_index,
                compute_type=self._COMPUTE_TYPE,
                vad_method="silero",
                # 输入已经是 Demucs 分离后的纯人声轨，无背景音乐干扰。
                # onset/offset 降低以减少漏检（默认 0.500/0.363 对弱人声过于激进）。
                vad_options={"vad_onset": 0.01},
                asr_options={
                    "beam_size": self._INFERENCE_PARAMS["beam_size"],
                    "temperatures": self._INFERENCE_PARAMS["temperature"],
                    "compression_ratio_threshold": self._INFERENCE_PARAMS["compression_ratio_threshold"],
                    "log_prob_threshold": self._INFERENCE_PARAMS["log_prob_threshold"],
                    "no_speech_threshold": self._INFERENCE_PARAMS["no_speech_threshold"],
                    "hallucination_silence_threshold": self._INFERENCE_PARAMS["hallucination_silence_threshold"],
                    "repetition_penalty": self._INFERENCE_PARAMS["repetition_penalty"],
                    "no_repeat_ngram_size": self._INFERENCE_PARAMS["no_repeat_ngram_size"],
                    "patience": self._INFERENCE_PARAMS["patience"],
                },
            )

        self._model_source = str(self._MODEL_NAME)
        self._model_cache_path = str(Path("checkpoints/hf_cache").resolve())

    def _infer_impl(
        self,
        input_data: Union[str, Path],
        language: Optional[str] = None,
    ) -> dict:
        """执行 WhisperX 语音识别推理。

        Returns:
            dict with keys: text (str), segments (list of {start, end, text, words})
        """
        import whisperx

        local_audio_path = Path(input_data)
        if not local_audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {local_audio_path}")

        local_device = self.device
        local_audio = whisperx.load_audio(str(local_audio_path))

        # 保音高变速：减慢至 _TEMPO 倍（rate < 1 → 音频时长 ×1/rate），
        # 让模型在更低的音素密度下识别；推理结束后时间戳统一乘以 _TEMPO 还原。
        local_audio = self._stretch_audio(local_audio, rate=self._TEMPO)
        logger.info(
            "ASR 预处理：保音高变速 tempo=%.2f 拉伸后时长 %.1fs",
            self._TEMPO, len(local_audio) / 16000,
            layer="MODEL", component="WhisperXEngine",
        )

        # 若调用方指定语言则固定使用，否则由 WhisperX 自动检测
        forced_language = language or None

        transcribe_kwargs: dict = {}
        if forced_language:
            transcribe_kwargs["language"] = forced_language
        # batch_size=1 强制顺序解码，使 condition_on_previous_text 在 chunk 间生效，
        # 避免长连续语音在 30s 边界处因上下文断裂导致的内容丢失。
        transcribed = self.model.transcribe(local_audio, batch_size=1, **transcribe_kwargs)

        # 转写结果中取实际语言（自动检测时由模型填入）
        detected_lang = str(transcribed.get("language") or "en")

        # 尝试加载 alignment 模型；不可用时降级为 Whisper 原始时间戳
        if detected_lang not in self._align_cache:
            try:
                self._align_cache[detected_lang] = whisperx.load_align_model(
                    language_code=detected_lang,
                    device=local_device,
                    model_dir=str(Path("checkpoints/torch_cache/hub/checkpoints").resolve()),
                )
            except Exception as exc:
                logger.warning(
                    "alignment 模型不可用 lang=%s err=%s — 降级为原始时间戳",
                    detected_lang, exc,
                    layer="MODEL", component="WhisperXEngine",
                )
                self._align_cache[detected_lang] = None

        align_entry = self._align_cache[detected_lang]
        if align_entry is not None:
            align_model, align_metadata = align_entry
            aligned = whisperx.align(
                transcribed["segments"],
                align_model,
                align_metadata,
                local_audio,
                device=local_device,
            )
            raw_segments = aligned["segments"]
        else:
            raw_segments = transcribed["segments"]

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
            local_segments, language=forced_language or detected_lang
        )

        # 间隔填补：对转录后仍存在的大间隔重新推理，补回被 VAD 跳过的语音
        local_segments = self._fill_gaps(
            local_audio, local_segments,
            language=forced_language or detected_lang,
        )

        # 时间戳还原：所有时间戳均在拉伸域内，乘以 _TEMPO 映射回原始时间轴
        local_segments = self._scale_timestamps(local_segments, factor=self._TEMPO)

        local_text = " ".join(s["text"] for s in local_segments)

        return {
            "text": local_text.strip(),
            "segments": local_segments,
        }

    def _fill_gaps(
        self,
        audio,
        segments: list[dict],
        *,
        language: str = "en",
        gap_threshold: float = 2.0,
        context_sec: float = 3.0,
    ) -> list[dict]:
        """对转录后仍存在的大间隔重新推理，补回被 VAD 跳过的语音段。

        对每个 > gap_threshold 秒的间隔，取前后各 context_sec 秒窗口重新转录，
        将落在间隔内（非上下文重叠区）的新段插入结果列表。
        """
        import whisperx
        import numpy as np

        if not segments:
            return segments

        SR = 16000  # whisperx.load_audio 固定输出 16kHz
        total_sec = len(audio) / SR

        # 收集所有大间隔（首段之前和尾段之后不处理）
        gaps: list[tuple[float, float]] = []
        for i in range(1, len(segments)):
            gap_s = float(segments[i - 1]["end"])
            gap_e = float(segments[i]["start"])
            if gap_e - gap_s > gap_threshold:
                gaps.append((gap_s, gap_e))

        if not gaps:
            return segments

        logger.info(
            "ASR 间隔填补: 发现 %d 处间隔 > %.1fs，逐一重新推理",
            len(gaps), gap_threshold, layer="MODEL",
        )

        extra: list[dict] = []
        transcribe_kwargs: dict = {"language": language}
        align_entry = self._align_cache.get(language)

        for gap_s, gap_e in gaps:
            win_s = max(0.0, gap_s - context_sec)
            win_e = min(total_sec, gap_e + context_sec)
            win_audio = audio[int(win_s * SR) : int(win_e * SR)]

            try:
                result = self.model.transcribe(win_audio, batch_size=1, **transcribe_kwargs)
            except Exception as exc:
                logger.warning("间隔填补推理失败 gap=%.1f-%.1f err=%s", gap_s, gap_e, exc, layer="MODEL")
                continue

            # 对齐得到词级时间戳，用于精确提取落在间隔内的词
            segs_to_use = result.get("segments", [])
            if align_entry is not None:
                try:
                    import whisperx as _wx
                    _am, _meta = align_entry
                    aligned = _wx.align(segs_to_use, _am, _meta, win_audio, device=self.device)
                    segs_to_use = aligned.get("segments", segs_to_use)
                except Exception:
                    pass

            gap_words: list[dict] = []
            for seg in segs_to_use:
                words = seg.get("words") or []
                if words:
                    for w in words:
                        w_s = float(w.get("start") or 0) + win_s
                        w_e = float(w.get("end") or 0) + win_s
                        # 词的中心点落在间隔内即纳入
                        if gap_s <= (w_s + w_e) / 2 <= gap_e:
                            gap_words.append({"word": w.get("word", ""), "start": w_s, "end": w_e})
                else:
                    # 无词时间戳：用段中心点判断
                    abs_s = float(seg.get("start") or 0) + win_s
                    abs_e = float(seg.get("end") or 0) + win_s
                    if gap_s <= (abs_s + abs_e) / 2 <= gap_e and abs_e > abs_s:
                        new_seg = {
                            "start": round(max(abs_s, gap_s), 3),
                            "end":   round(min(abs_e, gap_e), 3),
                            "text":  str(seg.get("text") or "").strip(),
                            "words": [],
                        }
                        if new_seg["text"]:
                            extra.append(new_seg)
                            logger.info(
                                "间隔填补插入(无词时间戳) %.1f-%.1f %r",
                                new_seg["start"], new_seg["end"], new_seg["text"][:60], layer="MODEL",
                            )

            if gap_words:
                new_seg = {
                    "start": round(gap_words[0]["start"], 3),
                    "end":   round(gap_words[-1]["end"], 3),
                    "text":  _join_words(gap_words),
                    "words": gap_words,
                }
                if new_seg["text"]:
                    extra.append(new_seg)
                    logger.info(
                        "间隔填补插入 %.1f-%.1f %r",
                        new_seg["start"], new_seg["end"], new_seg["text"][:60], layer="MODEL",
                    )

        if not extra:
            return segments

        merged = sorted(segments + extra, key=lambda s: float(s["start"]))
        return merged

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
                # 1.0s：说话人连续语流中的正常呼吸停顿；超过 1s 通常是真实句间间隔，不合并。
                _prev_tail = prev.get("text", "").rstrip()
                if (prev_words
                        and _prev_tail
                        and _prev_tail[-1] not in ".?!"
                        and float(seg.get("start") or 0) - float(prev.get("end") or 0) < 1.0):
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

    @staticmethod
    def _stretch_audio(audio: "Any", rate: float) -> "Any":
        """保音高变速：使用相位声码器改变音频速度但不改变音高。

        rate < 1 → 减速（时长变长）；rate > 1 → 加速（时长变短）。
        输入输出均为 16kHz float32 ndarray，与 whisperx.load_audio 兼容。
        """
        import librosa
        import numpy as np
        return librosa.effects.time_stretch(
            np.asarray(audio, dtype="float32"), rate=rate
        )

    @staticmethod
    def _scale_timestamps(segments: list[dict], factor: float) -> list[dict]:
        """将 segments（含词级时间戳）的所有时间字段统一乘以 factor。

        用于在拉伸域推理完毕后，将时间戳映射回原始时间轴（factor = _TEMPO）。
        """
        scaled: list[dict] = []
        for seg in segments:
            new_seg = dict(seg)
            new_seg["start"] = round(float(seg.get("start") or 0) * factor, 3)
            new_seg["end"]   = round(float(seg.get("end")   or 0) * factor, 3)
            new_words: list[dict] = []
            for w in seg.get("words") or []:
                nw = dict(w)
                if nw.get("start") is not None:
                    nw["start"] = round(float(nw["start"]) * factor, 3)
                if nw.get("end") is not None:
                    nw["end"]   = round(float(nw["end"])   * factor, 3)
                new_words.append(nw)
            new_seg["words"] = new_words
            scaled.append(new_seg)
        return scaled

    def _release_resources(self) -> None:
        if self.model is not None:
            del self.model

        self._align_cache.clear()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
