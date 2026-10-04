"""逐帧说话人活动引擎:NVIDIA Nemotron-3-Diarization(transformers 原生实现,端到端、无聚类)。

音频 → 每帧(0.01s)各说话人在说的概率 ``[帧数, 8]`` + 官方后处理(``extract_speaker_dict``,阈值 0.5)的说话段。
说话人通道按出场顺序排;换人由模型逐帧给出,不经"局部分割 + 全局聚类"。模型卡:最多 8 人,英语 / 普通话等多语,
训练含播客、电话、会议(约 1 万小时真实 + 8.3 万小时合成)。换人检测选型(vs pyannote diar 3.1、Streaming Sortformer v2.1:
构造真值无停顿接话召回 21/21,diar 3.1 只有 13/21)见 video 管线 docs/speaker_modules.md。

依赖 transformers>=5.18,与主环境不可共存 → ``ENV = "nemotron"``(见 requirements-nemotron.txt);重依赖一律在
方法内 import(主环境也要能 import 本模块以发现 ENV 声明)。
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

from atelier_core.core import logger
from ..base import BaseModel, load_local_first, models_dir


class Nemotron3DiarizationEngine(BaseModel):
    """逐帧说话人活动:音频文件 → ``{"frame_sec", "probs" [帧数, 8], "segments" [(起, 止, 说话人序号)]}``。"""
    HEAVY_INFERENCE = True   # 载权重上 GPU:仅管线上下文可用(base 闸 + 纪律测试对拍)
    ENV = "nemotron"

    _MODEL_NAME = "nvidia/Nemotron-3-Diarization"
    _FRAME_SEC = 0.01        # 模型卡:默认输出帧 10ms

    def __init__(self, device_id: Optional[int] = None) -> None:
        super().__init__()
        self.model_name = self._MODEL_NAME
        if device_id is not None:
            self.device = f"cuda:{device_id}" if device_id >= 0 else "cpu"

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        import torch
        from transformers import AutoModelForAudioFrameClassification, AutoProcessor

        local_device = device_id if device_id is not None else self.device

        def _load():
            return (AutoProcessor.from_pretrained(self._MODEL_NAME),
                    AutoModelForAudioFrameClassification.from_pretrained(self._MODEL_NAME))

        self.processor, self.model = load_local_first(_load, desc="Nemotron-3-Diarization")
        self.model.eval()
        if local_device != "cpu":
            self.model.to(torch.device(local_device))
        self._model_source = self._MODEL_NAME
        self._model_cache_path = str((models_dir() / "hf_cache").resolve())

    def _infer_impl(self, input_data: Union[str, Path], **_kwargs) -> dict:
        import librosa
        import torch

        p = Path(input_data)
        if not p.exists():
            raise FileNotFoundError(f"Nemotron3Diarization: 音频不存在 {p}")
        sr = self.processor.feature_extractor.sampling_rate
        y = librosa.load(str(p), sr=sr, mono=True)[0]
        inputs = self.processor(y, sampling_rate=sr).to(self.model.device, dtype=self.model.dtype)
        with torch.inference_mode():
            logits = self.model(**inputs).logits                      # (1, 帧数, 8),每帧 10ms
        segs = self.processor.extract_speaker_dict(logits, inputs.get("attention_mask"))[0]
        probs = torch.sigmoid(logits[0].float()).cpu().numpy()
        segments = sorted((float(s["Start"]), float(s["End"]), int(s["Speaker"])) for s in segs)
        logger.info("Nemotron3Diarization %s:%.0fs → %d 帧 × %d 人,说话段 %d", p.name, len(y) / sr,
                    probs.shape[0], probs.shape[1], len(segments), layer="ENGINES", component="Nemotron3DiarizationEngine")
        return {"frame_sec": self._FRAME_SEC, "probs": probs, "segments": segments}
