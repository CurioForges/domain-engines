"""WhisperEngine: openai-whisper 全文件单次推理 ASR 引擎。
(自 src/engines/whisper_engine.py 移植,业务逻辑零改动,仅换 logger/base import。)

  - 使用 openai-whisper 官方库
  - 整条人声音轨一次性送入，无分段切割
  - 分段策略与 openai-whisper 一致（按标点切分，保留大小写和标点）
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

from ... import logger
from ..base import BaseModel, models_dir


class WhisperEngine(BaseModel):
    """openai-whisper 全文件单次推理 ASR 引擎。"""
    HEAVY_INFERENCE = True   # 载权重上 GPU:仅管线上下文可用(base 闸 + 纪律测试对拍)

    _MODEL_NAME = "large-v3-turbo"

    def __init__(self, device_id: Optional[int] = None) -> None:
        super().__init__()
        self.model_name = self._MODEL_NAME
        if device_id is not None:
            self.device = f"cuda:{device_id}" if device_id >= 0 else "cpu"

    # ── 加载 ──────────────────────────────────────────────────────────────────

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        import whisper

        local_device = str(device_id if device_id is not None else self.device)
        device_type = "cuda" if "cuda" in local_device else "cpu"

        download_root = str((models_dir() / "hf_cache").resolve())
        self.model = whisper.load_model(
            self._MODEL_NAME,
            device=device_type,
            download_root=download_root,
        )
        self._model_source     = self._MODEL_NAME
        self._model_cache_path = download_root

    # ── 推理 ──────────────────────────────────────────────────────────────────

    def _infer_impl(
        self,
        input_data: Union[str, Path],
        language:   Optional[str] = None,
    ) -> dict:
        """全文件单次 ASR 推理，含 tempo 拉伸与时间戳还原。

        Returns:
            {"text": str, "segments": list[dict]}
        """
        import whisper

        local_path = Path(input_data)
        if not local_path.exists():
            raise FileNotFoundError(f"音频文件不存在: {local_path}")

        audio = whisper.load_audio(str(local_path))          # float32, 16kHz

        result = self.model.transcribe(
            audio,
            language=language or None,
            word_timestamps=True,
            verbose=False,
        )

        segments: list[dict] = []
        for seg in result.get("segments", []):
            words = [
                {
                    "word":  w.get("word", ""),
                    "start": round(float(w.get("start", 0)), 3),
                    "end":   round(float(w.get("end",   0)), 3),
                }
                for w in (seg.get("words") or [])
            ]
            segments.append({
                "start": round(float(seg["start"]), 3),
                "end":   round(float(seg["end"]),   3),
                "text":  seg["text"].strip(),
                "words": words,
                # 置信度指标（供下游判定识别可信度，如次片段糊音过滤）
                "avg_logprob":       float(seg.get("avg_logprob", 0.0)),
                "no_speech_prob":    float(seg.get("no_speech_prob", 0.0)),
                "compression_ratio": float(seg.get("compression_ratio", 0.0)),
            })

        logger.info(
            "ASR 完成 lang=%s segments=%d",
            result.get("language", "?"), len(segments),
            layer="ENGINES", component="WhisperEngine",
        )
        return {
            "text":     (result.get("text") or "").strip(),
            "segments": segments,
        }

    # ── 资源释放 ──────────────────────────────────────────────────────────────

    def _release_resources(self) -> None:
        if self.model is not None:
            del self.model
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
