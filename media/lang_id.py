"""LangIdEngine: NVIDIA AmberNet 口语语言识别(LID,NeMo)。

- 专用口语 LID(非借 ASR 检测):VoxLingua107 训练,107 语种(含 en/es/de/fr… 及
  ja/ko/zh),权重仅 ~111MB,单条 ~0.1s。S03 用它定源语言,再作显式 language 喂
  [[WhisperEngine]](专用 LID 比 Whisper 自判更稳,且 AmberNet/Whisper 同用 ISO-639 短码)。
- NeMo `EncDecSpeakerLabelModel`。(原先与 Canary 配合按语种路由;Canary 因整段吞内容
  已删,现统一 Whisper——LID 仍保留定源语言。详见 [[project_asr_engine_eval]]。)
- 权重:本地 `checkpoints/langid/langid_ambernet.nemo`。**HF 仓库 gated**,经 NeMo
  ``from_pretrained``(走 NGC)下载后 ``save_to`` 到规范路径(见下方缺失提示)。
- 输出:BCP-47/ISO-639 短码字符串(如 "en"/"es"/"zh")。
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

from atelier_core.core import logger
from ..base import BaseModel, load_local_first, models_dir


class LangIdEngine(BaseModel):
    """AmberNet 口语语言识别(NeMo EncDecSpeakerLabelModel,VoxLingua107 107 语种)。"""

    HEAVY_INFERENCE = True   # 载权重上 GPU:仅管线上下文可用(base 闸 + 纪律测试对拍)

    _LID_MAX_SEC = 60   # LID 只需一小段代表性语音;长轨截断省显存/提速(不损准确)

    _NEMO_SUBDIR = "langid"
    _NEMO_FILE = "langid_ambernet.nemo"

    def __init__(self, device_id: Optional[int] = None) -> None:
        super().__init__()
        if device_id is not None:
            self.device = f"cuda:{device_id}" if device_id >= 0 else "cpu"

    # ── 加载 ──────────────────────────────────────────────────────────────────

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        from nemo.collections.asr.models import EncDecSpeakerLabelModel

        nemo_path = models_dir() / self._NEMO_SUBDIR / self._NEMO_FILE
        local_device = str(device_id if device_id is not None else self.device)

        def _fetch() -> None:
            # HF 仓 gated,改经 NeMo from_pretrained 走 NGC(公开)拉取后另存为规范 .nemo。
            logger.info("AmberNet LID 经 NeMo from_pretrained(NGC)下载…",
                        layer="ENGINES", component="LangId")
            nemo_path.parent.mkdir(parents=True, exist_ok=True)
            EncDecSpeakerLabelModel.from_pretrained("langid_ambernet").save_to(str(nemo_path))

        # 本地优先:.nemo 自包含,restore_from 纯本地;缺/坏才兜底 NGC 下载后重载。
        self.model = load_local_first(
            lambda: EncDecSpeakerLabelModel.restore_from(str(nemo_path), map_location=local_device),
            fetch=_fetch, desc="AmberNet LID")
        self.model.eval()
        self._model_source = str(nemo_path)

    # ── 推理 ──────────────────────────────────────────────────────────────────

    def _infer_impl(self, input_data: Union[str, Path]) -> dict:
        """识别音频源语言 → ``{"lang": ISO-639 短码, "prob": top1 softmax 概率}``。

        与官方 ``get_label`` 同一路径(重采样到训练采样率 → ``infer_segment`` → logits argmax,标签一致),
        **另取 softmax 概率作置信度**(非官方输出:get_label 只返标签)。概率低 = 该说话人口音/内容超出模型
        能力(实测判错时 top1 均值 0.48、判对 0.90),调用方据此决定是否采信。"""
        import librosa
        import soundfile as sf
        import torch

        local_path = Path(input_data)
        if not local_path.exists():
            raise FileNotFoundError(f"音频文件不存在: {local_path}")

        # 降单声道 + 只取前 _LID_MAX_SEC 秒:NeMo 不降混多声道(Demucs vocals 为立体声),
        # 且长轨全量喂 AmberNet 会吃显存/变慢,一小段足够定语言。
        data, sr = sf.read(str(local_path), dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        target_sr = self.model._cfg.train_ds.get("sample_rate", 16000)
        if sr != target_sr:
            data = librosa.resample(data, orig_sr=sr, target_sr=target_sr)
        data = data[: int(self._LID_MAX_SEC * target_sr)]
        with torch.no_grad():
            _, logits = self.model.infer_segment(data)
        probs = torch.softmax(logits[0].float(), dim=0)
        idx = int(probs.argmax())
        labels = list(self.model._cfg["train_ds"]["labels"])
        return {"lang": str(labels[idx]).strip().lower(), "prob": round(float(probs[idx]), 4)}
