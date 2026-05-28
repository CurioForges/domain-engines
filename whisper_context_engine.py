"""WhisperContextEngine: WhisperX VAD 覆盖 + 逐段 initial_prompt 上下文链。

两阶段推理：
  Pass 1  — 标准 WhisperX transcribe() → 获取 VAD 分段边界 + 初步文本
  Pass 2  — 对每个 VAD 段，以前段文本为 initial_prompt 调用底层
            faster-whisper 重转录，解决跨段术语漂移问题
  Align   — wav2vec 强制对齐，与 WhisperXEngine 完全相同
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

from .whisperx_engine import WhisperXEngine, _join_words
from src.common import logger

# initial_prompt 保留的最大字符数（约 100-150 词，足够术语锚定）
_PROMPT_MAX_CHARS = 500


class WhisperContextEngine(WhisperXEngine):
    """VAD 覆盖率 + 跨段上下文连贯性的混合 ASR 引擎。

    继承 WhisperXEngine 的全部加载逻辑（silero VAD、对齐模型缓存、
    _fix_segments、_fill_gaps、_scale_timestamps 等），仅替换推理核心：

      WhisperXEngine: VAD → 批量独立解码（无跨段上下文）
      WhisperContextEngine:
        Pass 1  WhisperX VAD + 初步转录 → 获得段落边界
        Pass 2  逐段顺序调用 fw_model.transcribe(
                    chunk, initial_prompt=前段文本[-500:]
                )   → 利用 Whisper decoder 前缀机制传递术语上下文
        Align   wav2vec 对齐（与 WhisperXEngine 相同）
    """

    def _infer_impl(
        self,
        input_data: Union[str, Path],
        language: Optional[str] = None,
    ) -> dict:
        import whisperx

        local_audio_path = Path(input_data)
        if not local_audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {local_audio_path}")

        local_device = self.device
        local_audio = whisperx.load_audio(str(local_audio_path))
        local_audio = self._stretch_audio(local_audio, rate=self._TEMPO)
        logger.info(
            "ASR 预处理：保音高变速 tempo=%.2f 拉伸后时长=%.1fs",
            self._TEMPO, len(local_audio) / 16000,
            layer="ENGINE", component="WhisperContextEngine",
        )

        forced_language = language or None
        transcribe_kwargs: dict = {}
        if forced_language:
            transcribe_kwargs["language"] = forced_language

        # ── Pass 1: WhisperX 标准转录，取 VAD 段落边界 ─────────────────
        first_pass = self.model.transcribe(local_audio, batch_size=1, **transcribe_kwargs)
        detected_lang = str(first_pass.get("language") or "en")
        vad_segs = first_pass.get("segments", [])

        logger.info(
            "ASR Pass1 (VAD) 完成: lang=%s segments=%d",
            detected_lang, len(vad_segs),
            layer="ENGINE", component="WhisperContextEngine",
        )

        # ── Pass 2: 语音簇边界重转录 ─────────────────────────────────────
        # self.model.model = faster_whisper.WhisperModel 子类
        fw_model = self.model.model
        SR = 16000
        params = self._INFERENCE_PARAMS

        # 只在 ≥ _CLUSTER_GAP 的间隔后才重转录：
        #   - 密集对话段（短间隔）全部沿用 Pass 1，避免 Whisper 把紧邻
        #     prompt 文本重复到输出（prompt repetition 幻觉）
        #   - 大间隔后的新语音簇是术语漂移的真正风险点，在此注入上下文
        _MIN_RECHUNK  = 3.0   # seconds — chunk 最短时长，过短则幻觉风险高
        _CLUSTER_GAP  = 5.0   # seconds — 超过此间隔视为新语音簇

        context_history: list[tuple[float, str]] = []  # (end_time, text)
        prev_seg_end: float = 0.0
        raw_segs: list[dict] = []
        retranscribed = 0

        for vad_seg in vad_segs:
            seg_start = float(vad_seg.get("start") or 0)
            seg_end   = float(vad_seg.get("end") or 0)
            chunk_dur = seg_end - seg_start
            gap       = seg_start - prev_seg_end

            # 条件不满足 → 直接沿用 Pass 1
            if chunk_dur < _MIN_RECHUNK or gap < _CLUSTER_GAP:
                raw_segs.append(vad_seg)
                context_history.append((seg_end, str(vad_seg.get("text", ""))))
                prev_seg_end = seg_end
                continue

            # 新语音簇：用累积上下文重转录
            chunk = local_audio[int(seg_start * SR) : int(seg_end * SR)]
            all_ctx = " ".join(t for (_, t) in context_history)
            init_prompt = all_ctx[-_PROMPT_MAX_CHARS:].strip() or None

            try:
                gen, _ = fw_model.transcribe(
                    chunk,
                    language=forced_language or detected_lang,
                    task="transcribe",
                    # Pass 2 轻量参数：目标是术语锚定而非最高质量，
                    # 避免 beam_size=8 + patience=2 + 6 温度回退的慢路径
                    beam_size=5,
                    temperature=0.0,
                    compression_ratio_threshold=params["compression_ratio_threshold"],
                    log_prob_threshold=params["log_prob_threshold"],
                    no_speech_threshold=params["no_speech_threshold"],
                    repetition_penalty=params["repetition_penalty"],
                    no_repeat_ngram_size=params["no_repeat_ngram_size"],
                    patience=1.0,
                    word_timestamps=True,
                    vad_filter=False,
                    condition_on_previous_text=True,
                    initial_prompt=init_prompt,
                )
            except Exception as exc:
                logger.warning(
                    "Pass2 重转录失败 seg=%.1f-%.1f err=%s — 回退到 Pass1",
                    seg_start, seg_end, exc,
                    layer="ENGINE", component="WhisperContextEngine",
                )
                raw_segs.append(vad_seg)
                context_history.append((seg_end, str(vad_seg.get("text", ""))))
                prev_seg_end = seg_end
                continue

            chunk_texts: list[str] = []
            for seg in gen:
                s = min(max(float(seg.start), 0.0), chunk_dur)
                e = min(max(float(seg.end),   0.0), chunk_dur)
                words = []
                for w in seg.words or []:
                    ws = min(max(float(w.start), 0.0), chunk_dur)
                    we = min(max(float(w.end),   0.0), chunk_dur)
                    words.append({
                        "word":  w.word,
                        "start": round(ws + seg_start, 3),
                        "end":   round(we + seg_start, 3),
                    })
                raw_segs.append({
                    "start": round(s + seg_start, 3),
                    "end":   round(e + seg_start, 3),
                    "text":  seg.text,
                    "words": words,
                })
                chunk_texts.append(seg.text.strip())

            seg_text = " ".join(chunk_texts).strip()
            context_history.append((seg_end, seg_text))
            context_history = [(e, t) for (e, t) in context_history if seg_start - e < 600]
            prev_seg_end = seg_end
            retranscribed += 1

        logger.info(
            "ASR Pass2 完成: total=%d retranscribed=%d",
            len(raw_segs), retranscribed,
            layer="ENGINE", component="WhisperContextEngine",
        )

        # ── 对齐（与 WhisperXEngine 相同）───────────────────────────────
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
                    layer="ENGINE", component="WhisperContextEngine",
                )
                self._align_cache[detected_lang] = None

        align_entry = self._align_cache[detected_lang]
        if align_entry is not None:
            align_model, align_metadata = align_entry
            aligned = whisperx.align(
                raw_segs, align_model, align_metadata, local_audio, device=local_device,
            )
            raw_segs = aligned["segments"]

        # ── 整理输出格式 ─────────────────────────────────────────────────
        local_segments: list[dict] = []
        for seg in raw_segs:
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

        local_segments = self._fix_segments(
            local_segments, language=forced_language or detected_lang
        )
        local_segments = self._fill_gaps(
            local_audio, local_segments,
            language=forced_language or detected_lang,
        )
        local_segments = self._scale_timestamps(local_segments, factor=self._TEMPO)

        local_text = " ".join(s["text"] for s in local_segments)
        return {
            "text": local_text.strip(),
            "segments": local_segments,
        }
