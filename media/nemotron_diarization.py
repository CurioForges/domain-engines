"""逐帧说话人活动引擎:NVIDIA Nemotron-3-Diarization(transformers 原生实现,端到端、无聚类)。

音频 → 每帧(0.01s)各说话人在说的概率 ``[帧数, 8]`` + 官方后处理(``extract_speaker_dict``,阈值 0.5)的说话段。
说话人通道按出场顺序排;换人由模型逐帧给出,不经"局部分割 + 全局聚类"。模型卡:最多 8 人,英语 / 普通话等多语,
训练含播客、电话、会议(约 1 万小时真实 + 8.3 万小时合成)。换人检测选型(vs pyannote diar 3.1、Streaming Sortformer v2.1:
构造真值无停顿接话召回 21/21,diar 3.1 只有 13/21)见 video 管线 docs/speaker_modules.md。

依赖 transformers>=5.18,与主环境不可共存 → ``ENV = "hf5-media"``(见 requirements-hf5-media.txt);重依赖一律在
方法内 import(主环境也要能 import 本模块以发现 ENV 声明)。
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Union

logger = logging.getLogger(__name__)
from ..base import BaseModel, load_local_first, models_dir


class Nemotron3DiarizationEngine(BaseModel):
    """逐帧说话人活动:音频文件 → ``{"frame_sec", "probs" [帧数, 8], "segments" [(起, 止, 说话人序号)]}``。
    
    接口地址：engines.Nemotron3DiarizationEngine
    
    输入（data 为 JSON 对象）：
      init：构造参数对象，可省略。
      kwargs：推理参数对象，按下方参数填写。
      args：位置参数数组，可省略；与 kwargs 对应同一套推理参数，不重复填写。
    
    构造参数（data.init）：
      device_id：Optional[int]；可省略，默认 None。
    
    推理参数（data.kwargs）：
      input_data：Union[str, Path]；必填。
      可接收额外关键字参数，具体行为见本引擎说明。
    
    返回值：
      dict
      普通值直接返回；图像、数组和张量返回引擎域文件引用，可传给后续引擎还原。
    
    执行约定：
      本域内串行完成加载、推理和资源释放；失败返回 execution_failed。
      call_id 可选，用于业务调用去重与取消；不传时采用内核 message_id。
      job_id、attempt、step 为可选审计字段。模型依赖与权重在实际调用时检查。
    """
    HEAVY_INFERENCE = True   # 载权重上 GPU:仅管线上下文可用(base 闸 + 纪律测试对拍)
    VRAM_GB = 3.0            # 权重 0.37G + 帧级概率缓冲;< 单卡容量 → 批量可按卡各一份
    ENV = 'hf5-media'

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
        logger.info("Nemotron3Diarization %s:%.0fs → %d 帧 × %d 人,说话段 %d", p.name, len(y) / sr, probs.shape[0], probs.shape[1], len(segments), extra={'layer': "ENGINES", 'component': "Nemotron3DiarizationEngine"})
        return {"frame_sec": self._FRAME_SEC, "probs": probs, "segments": segments}
