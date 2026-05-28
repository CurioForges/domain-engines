"""WhisperEngine: faster-whisper 单卡推理，无 VAD 预过滤。

双卡并发由管线层负责，与 IndexTTSEngine 模式一致：
  一个引擎实例 = 一张 GPU，管线负责音频切分、起两个实例并发、合并时间戳。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Union

from .base import BaseModel
from .whisperx_engine import WhisperXEngine as _WhisperX
from src.common import logger


class WhisperEngine(BaseModel):
    """无 VAD 预过滤的 faster-whisper ASR 引擎，单卡。"""

    _MODEL_NAME = "large-v3"
    _COMPUTE_TYPE = "float32"
    _TEMPO: float = 0.85

    _INFERENCE_PARAMS = {
        "beam_size": 8,
        "temperature": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        "compression_ratio_threshold": 2.4,
        "log_prob_threshold": -1.0,
        "no_speech_threshold": 1.0,
        "hallucination_silence_threshold": 2.0,
        "repetition_penalty": 1.05,
        "no_repeat_ngram_size": 3,
        "patience": 2.0,
    }

    def __init__(self, device_id: Optional[int] = None):
        super().__init__()
        self.model_name = self._MODEL_NAME
        self._align_model: Any = None
        self._align_meta: Any = None
        self._align_lang: str | None = None
        if device_id is not None:
            self.device = f"cuda:{device_id}" if device_id >= 0 else "cpu"

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        import os
        from faster_whisper import WhisperModel

        # cuda_malloc_async: del model 后 VRAM 真正还给 CUDA 驱动而非留在 cub_caching 内部池。
        os.environ["CT2_CUDA_ALLOCATOR"] = "cuda_malloc_async"

        local_device = str(device_id if device_id is not None else self.device)
        device_type, device_index = self._parse_device(local_device)

        self.model = WhisperModel(
            self._MODEL_NAME,
            device=device_type,
            device_index=device_index,
            compute_type=self._COMPUTE_TYPE,
            download_root=str(Path("checkpoints/hf_cache").resolve()),
        )
        self._model_source = self._MODEL_NAME
        self._model_cache_path = str(Path("checkpoints/hf_cache").resolve())

    def _infer_impl(
        self,
        input_data: Union[str, Path, Any],
        language: Optional[str] = None,
        audio_offset: float = 0.0,
    ) -> dict:
        """推理单段音频。

        input_data 为路径时自动加载并拉伸；为 numpy 数组时视为管线已拉伸的半段，直接推理。
        audio_offset 为原始时间轴偏移（秒），供管线拼接第二半段时传入。
        """
        import numpy as np
        import whisperx

        if isinstance(input_data, (str, Path)):
            audio = whisperx.load_audio(str(input_data))
            audio = self._stretch_audio(audio, rate=self._TEMPO)
        else:
            audio = np.asarray(input_data, dtype="float32")

        params = self._INFERENCE_PARAMS
        gen, info = self.model.transcribe(
            audio,
            language=language or None,
            task="transcribe",
            beam_size=params["beam_size"],
            temperature=params["temperature"],
            compression_ratio_threshold=params["compression_ratio_threshold"],
            log_prob_threshold=params["log_prob_threshold"],
            no_speech_threshold=params["no_speech_threshold"],
            hallucination_silence_threshold=params["hallucination_silence_threshold"],
            repetition_penalty=params["repetition_penalty"],
            no_repeat_ngram_size=params["no_repeat_ngram_size"],
            patience=params["patience"],
            condition_on_previous_text=True,
            word_timestamps=True,
            vad_filter=False,
        )

        detected_lang = language or str(info.language or "en")
        raw_segs: list[dict] = []
        for seg in gen:
            words = [
                {"word": w.word, "start": round(w.start, 3), "end": round(w.end, 3)}
                for w in (seg.words or [])
            ]
            raw_segs.append({
                "start": round(seg.start, 3),
                "end":   round(seg.end,   3),
                "text":  seg.text,
                "words": words,
            })

        logger.info(
            "转录完成 device=%s lang=%s segments=%d",
            self.device, detected_lang, len(raw_segs),
            layer="ENGINE", component="WhisperEngine",
        )

        # wav2vec 对齐（单设备，无需加锁）
        if self._align_lang != detected_lang:
            try:
                self._align_model, self._align_meta = whisperx.load_align_model(
                    language_code=detected_lang,
                    device=self.device,
                    model_dir=str(Path("checkpoints/torch_cache/hub/checkpoints").resolve()),
                )
                self._align_lang = detected_lang
            except Exception as exc:
                logger.warning(
                    "alignment 不可用 %s: %s — 使用原始时间戳",
                    detected_lang, exc,
                    layer="ENGINE", component="WhisperEngine",
                )
                self._align_model = None

        if self._align_model is not None:
            aligned = whisperx.align(
                raw_segs, self._align_model, self._align_meta, audio, device=self.device,
            )
            raw_segs = aligned["segments"]

        local_segs: list[dict] = []
        for seg in raw_segs:
            words = [
                {"word": w.get("word", ""), "start": w.get("start"), "end": w.get("end")}
                for w in seg.get("words", [])
            ]
            _WhisperX._interpolate_missing_timestamps(
                words, seg.get("start", 0), seg.get("end", 0)
            )
            local_segs.append({
                "start": seg.get("start", 0),
                "end":   seg.get("end",   0),
                "text":  seg.get("text",  ""),
                "words": words,
            })

        scaled = self._scale_timestamps(local_segs, factor=self._TEMPO)
        if audio_offset:
            for seg in scaled:
                seg["start"] = round(seg["start"] + audio_offset, 3)
                seg["end"]   = round(seg["end"]   + audio_offset, 3)
                for w in seg.get("words", []):
                    if w.get("start") is not None:
                        w["start"] = round(w["start"] + audio_offset, 3)
                    if w.get("end") is not None:
                        w["end"]   = round(w["end"]   + audio_offset, 3)

        local_text = " ".join(s["text"].strip() for s in scaled)
        return {
            "text": local_text.strip(),
            "segments": scaled,
        }

    def _release_resources(self) -> None:
        if self._align_model is not None:
            del self._align_model
            self._align_model = None
        if self.model is not None:
            del self.model

        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    @staticmethod
    def _parse_device(device_str: str) -> tuple[str, int]:
        if "cuda" in device_str:
            idx = int(device_str.split(":")[-1]) if ":" in device_str else 0
            return "cuda", idx
        return "cpu", 0

    @staticmethod
    def _find_split_point(audio: Any, sr: int = 16000) -> Optional[int]:
        """在 [40%, 60%] 区间内找最长静音段作为切分点。

        扫描 50ms 窗口的 RMS 能量，将低于中位数 10% 的帧标记为静音，
        在 [40%, 60%] 范围内取最长的连续静音段（≥100ms）的中心。
        范围内无满足条件的静音时：
          - 音频 < 30 分钟 → 返回 None，降级为单卡处理
          - 音频 ≥ 30 分钟 → 返回中点（保证两半均衡）
        """
        import numpy as np

        n = len(audio)
        mid = n // 2
        win = int(0.05 * sr)
        hop = int(0.025 * sr)

        n_frames = (n - win) // hop
        if n_frames <= 0:
            return mid

        rms = np.array([
            np.sqrt(np.mean(audio[i * hop: i * hop + win] ** 2))
            for i in range(n_frames)
        ])

        threshold = max(np.median(rms) * 0.10, 1e-5)
        silence = rms < threshold
        min_frames = max(4, int(0.1 * sr / hop))

        candidates: list[tuple[int, int]] = []
        i = 0
        while i < len(silence):
            if silence[i]:
                j = i
                while j < len(silence) and silence[j]:
                    j += 1
                if j - i >= min_frames:
                    center = ((i + j) // 2) * hop + win // 2
                    candidates.append((center, j - i))
                i = j
            else:
                i += 1

        lo, hi = int(0.4 * n), int(0.6 * n)
        in_range = [(c, d) for c, d in candidates if lo <= c <= hi]
        if in_range:
            return max(in_range, key=lambda x: x[1])[0]

        if n / sr < 1800:
            return None
        logger.warning(
            "[40%%,60%%] 内无满足条件的静音段，音频时长 %.0fs — 兜底在中点切分",
            n / sr, layer="ENGINE", component="WhisperEngine",
        )
        return mid

    @staticmethod
    def _stretch_audio(audio: Any, rate: float) -> Any:
        import librosa
        import numpy as np
        return librosa.effects.time_stretch(
            np.asarray(audio, dtype="float32"), rate=rate
        )

    @staticmethod
    def _scale_timestamps(segments: list[dict], factor: float) -> list[dict]:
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
