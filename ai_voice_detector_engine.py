"""AI 合成语音检测引擎。

职责：判断一段参考音频是否为 AI 合成（TTS/deepfake），
用于说话人声纹参考的合法性筛查。

检测结果驱动备用参考音频的替换逻辑（见 video_translation.py）。
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from .base import BaseModel
from src.common.config import get_models_dir


class AIVoiceDetectorEngine(BaseModel):
    """基于 HuggingFace audio-classification 管道的 AI 语音检测引擎。

    用法：
        with AIVoiceDetectorEngine() as engine:
            result = engine.infer(audio=Path("ref.wav"))
            # result: {"is_ai": bool, "confidence": float, "label": str}
    """

    _MODEL_NAME = "MelodyMachine/Deepfake-audio-detection-V2"
    _LOAD_PROGRESS_REFRESH_SEC: float = 0.0
    _INFER_PROGRESS_REFRESH_SEC: float = 0.0

    # label 关键词 → 认为是 AI 合成
    _AI_KEYWORDS = ("ai", "fake", "spoof", "synthetic", "generated", "tts", "bonafide" )
    # "bonafide" 在某些 ASVspoof 模型里是真人，所以这里**不**包含；
    # 只要 label 含下面关键词才算 AI
    _AI_LABEL_KEYWORDS = ("ai", "fake", "spoof", "synthetic", "generated", "tts")

    def __init__(self, model_id: Optional[str] = None) -> None:
        super().__init__()
        self.model_name = model_id or self._MODEL_NAME
        self.device = "cpu"

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        from transformers import pipeline  # type: ignore[import]

        from src.common.config import get_hf_token
        hf_cache = get_models_dir() / "hf_cache"
        token = get_hf_token() or None
        self.model = pipeline(
            "audio-classification",
            model=self.model_name,
            device="cpu",
            cache_dir=str(hf_cache),
            token=token,
        )
        self._model_source = self.model_name
        self._model_cache_path = str(hf_cache)

    def _infer_impl(  # type: ignore[override]
        self,
        audio: Path,
    ) -> dict:
        """检测音频是否为 AI 合成。

        Args:
            audio: 待检测音频路径（WAV/MP3 均可）。

        Returns:
            dict with keys:
                is_ai      — True 表示模型认为是 AI 合成
                confidence — AI 标签对应的置信度（0-1）
                label      — 模型返回的原始标签名
                all_scores — 完整分类结果列表
        """
        import soundfile as sf  # type: ignore[import]
        import numpy as np

        src = Path(audio)
        if not src.exists():
            raise FileNotFoundError(f"检测音频不存在: {src}")

        data, sr = sf.read(str(src), dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)

        raw_results: list[dict] = self.model({"array": data, "sampling_rate": sr})  # type: ignore[misc]

        # 在分类结果中找 AI 相关标签
        ai_score = 0.0
        ai_label = ""
        for item in raw_results:
            label_lower = item["label"].lower()
            if any(k in label_lower for k in self._AI_LABEL_KEYWORDS):
                ai_score = float(item["score"])
                ai_label = item["label"]
                break

        if not ai_label:
            # 模型标签不含已知关键词：取得分最高的标签，由调用方判断
            top = max(raw_results, key=lambda x: x["score"])
            ai_label = top["label"]
            ai_score = float(top["score"])

        return {
            "is_ai": ai_score >= 0.5,
            "confidence": ai_score,
            "label": ai_label,
            "all_scores": raw_results,
        }

    def _release_resources(self) -> None:
        if self.model is not None:
            del self.model
