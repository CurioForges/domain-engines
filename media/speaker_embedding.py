"""Pyannote wespeaker 声纹嵌入引擎（说话人确认/纠错用）。
(自 src/engines/speaker_embedding_engine.py 移植,业务逻辑零改动;
HF token 改直读 .env 环境变量——引擎纯净,不回头够 config。)
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np
import torch

from ..base import BaseModel


class SpeakerEmbeddingEngine(BaseModel):
    """Pyannote wespeaker 声纹嵌入引擎（说话人确认/纠错用）。

    给定一段单声道波形，返回 L2 归一化的说话人嵌入向量；两向量余弦相似度
    越高越可能是同一人。用于把 ASR 段音频与各说话人主参考比对，校正 diar
    把短插话并入主说话人长块的零星错标。

    注意：wespeaker 模型要求 16kHz 输入，引擎内部统一重采样——喂错采样率会
    让嵌入失真、不同说话人也"相似"，务必走本引擎而非直接调模型。
    """
    HEAVY_INFERENCE = True   # 载权重上 GPU:仅管线上下文可用(base 闸 + 纪律测试对拍)

    _MODEL_ID = "pyannote/wespeaker-voxceleb-resnet34-LM"
    _TARGET_SR = 16000

    def __init__(self, device_id: Optional[int] = None):
        """初始化声纹嵌入引擎。

        Args:
            device_id: GPU 设备 ID（None=自动最优, 0=GPU0, 1=GPU1, -1=CPU）
        """
        super().__init__()
        if device_id is not None:
            self.device = f"cuda:{device_id}" if device_id >= 0 else "cpu"

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        from pyannote.audio.pipelines.speaker_verification import (
            PretrainedSpeakerEmbedding,
        )

        local_device = device_id if device_id is not None else self.device
        local_token = os.environ.get("HUGGINGFACE_TOKEN", "").strip()
        if not local_token:
            raise ValueError(
                "HuggingFace token not found.\n"
                "在 .env 的 HUGGINGFACE_TOKEN 中配置（组装点 config.load 会载入）。"
            )

        self.model = PretrainedSpeakerEmbedding(
            self._MODEL_ID,
            device=torch.device(local_device if local_device else "cpu"),
            use_auth_token=local_token,
        )

    def _infer_impl(self, audio, sample_rate: int) -> np.ndarray:
        """返回单段音频的 L2 归一化嵌入向量。

        Args:
            audio:       1-D（或多声道，自动取均值）float 波形数组
            sample_rate: audio 的采样率，内部统一重采样到 16kHz
        """
        import torchaudio.functional as AF

        wav = torch.as_tensor(np.asarray(audio), dtype=torch.float32)
        if wav.ndim > 1:
            wav = wav.mean(dim=tuple(range(wav.ndim - 1)))  # 折叠到单声道
        if sample_rate != self._TARGET_SR:
            wav = AF.resample(wav, sample_rate, self._TARGET_SR)

        vec = np.asarray(self.model(wav.reshape(1, 1, -1))).reshape(-1)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    def _release_resources(self) -> None:
        if self.model is not None:
            del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
