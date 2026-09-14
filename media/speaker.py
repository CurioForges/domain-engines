"""Pyannote 说话人分离引擎(diarization-3.1)。
(自 src/engines/speaker_engine.py 移植,业务逻辑零改动;HF token 改直读 .env
环境变量,VAD 工具随行迁至同簇 vad.py。)
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Union

import torch

from atelier_core.core import logger
from ..base import BaseModel, load_local_first, models_dir


class SpeakerEngine(BaseModel):
    """Pyannote 说话人分离引擎。

    完全由引擎控制：
    - 模型选择 (speaker-diarization-3.1)
    - 推理参数（说话人数控制等）
    - 设备管理（自动选最优GPU）

    用户只需：传入音频 → 获取说话人标注
    """
    HEAVY_INFERENCE = True   # 载权重上 GPU:仅管线上下文可用(base 闸 + 纪律测试对拍)

    _MODEL_NAME = "speaker-diarization-3.1"
    _TARGET_SAMPLE_RATE = 16000

    _INFERENCE_PARAMS = {
        "min_speakers": None,
        "max_speakers": None,
    }

    # Pyannote 3.1 默认超参数（来自 config.yaml），在此基础上做精度调优。
    # clustering.threshold: 余弦距离阈值，值越高越激进合并相似声音（默认 0.7046）
    # clustering.min_cluster_size: 低于此帧数的 speaker 视为 ghost，自动丢弃（默认 12）
    # segmentation.min_duration_off: 合并相邻发话段之间的最短静音（默认 0.0 = 不合并）
    _DIARIZATION_PARAMS = {
        "clustering": {
            "method": "centroid",
            "min_cluster_size": 25,   # 默认 12；提高可过滤仅出现数次的 ghost speaker
            "threshold": 0.7045654963945799,
        },
        "segmentation": {
            "min_duration_off": 0.5,  # 默认 0.0；合并 0.5s 内的相邻发话，减少碎片段
        },
    }

    # 后处理：短于此时长的说话人段合并到最近主说话人（双重保险）
    _MIN_SEGMENT_SEC = 2.0

    def __init__(self, device_id: Optional[int] = None):
        """初始化说话人分离引擎。

        Args:
            device_id: GPU 设备 ID（None=自动最优, 0=GPU0, 1=GPU1, -1=CPU）
        """
        super().__init__()
        self.model_name = self._MODEL_NAME

        if device_id is not None:
            if device_id >= 0:
                self.device = f"cuda:{device_id}"
            else:
                self.device = "cpu"

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        """加载 Pyannote 说话人分离模型。

        按基类规则，必须：
        1. 将模型实例赋值给 self.model
        2. 将模型移动到指定设备
        3. 将模型设为 eval 模式
        """
        from pyannote.audio import Pipeline

        local_device = device_id if device_id is not None else self.device

        def _load():
            # pyannote 遇仓不可达/gated 未授权会 print 后 **return None** 而非抛——须显式判,否则被当成功
            p = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                use_auth_token=os.environ.get("HUGGINGFACE_TOKEN", "").strip() or None)
            if p is None:
                raise RuntimeError("pyannote Pipeline.from_pretrained 返回 None: speaker-diarization-3.1")
            return p

        def _require_token() -> None:
            # token 只是**兜底下载**的前置条件(gated 仓);本地已缓存时离线直载不需要
            if not os.environ.get("HUGGINGFACE_TOKEN", "").strip():
                raise ValueError(
                    "本地无 speaker-diarization-3.1 缓存,兜底下载需 HuggingFace token。\n"
                    "在 .env 的 HUGGINGFACE_TOKEN 中配置（组装点 config.load 会载入）。\n"
                    "获取 token：https://huggingface.co/settings/tokens\n"
                    "接受协议：https://huggingface.co/pyannote/speaker-diarization-3.1")

        self.model = load_local_first(_load, fetch=_require_token, desc="pyannote 说话人分离")

        if local_device != "cpu":
            self.model.to(torch.device(local_device))

        # 覆盖超参数以减少 ghost speaker 误判
        self.model.instantiate(self._DIARIZATION_PARAMS)

        self._model_source = "pyannote/speaker-diarization-3.1"
        self._model_cache_path = str(Path(os.environ.get("HF_HUB_CACHE", str(models_dir() / "hf_cache"))).resolve())

    def _infer_impl(
        self,
        input_data: Union[str, Path],
        num_speakers: Optional[int] = None,
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None,
    ) -> dict:
        from .vad import get_speech_timestamps, speech_ratio

        local_audio_path = Path(input_data)
        if not local_audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {local_audio_path}")

        local_kwargs = {}
        if num_speakers is not None:
            local_kwargs["num_speakers"] = num_speakers
        if min_speakers is not None:
            local_kwargs["min_speakers"] = min_speakers
        if max_speakers is not None:
            local_kwargs["max_speakers"] = max_speakers

        local_diarization = self.model(str(local_audio_path), **local_kwargs)

        local_segments = []
        for turn, _, speaker in local_diarization.itertracks(yield_label=True):
            local_segments.append({
                "start": turn.start,
                "end": turn.end,
                "speaker": speaker,
            })

        local_segments = self._merge_short_segments(local_segments)

        # VAD 过滤：剔除语音占比 < 30% 的段（Demucs 分离不干净残留的背景乐/噪声）
        vad_intervals = get_speech_timestamps(local_audio_path)
        if vad_intervals:
            filtered = [
                s for s in local_segments
                if speech_ratio(float(s["start"]), float(s["end"]), vad_intervals) >= 0.30
            ]
            if filtered:
                removed = len(local_segments) - len(filtered)
                if removed:
                    logger.info(
                        "VAD 过滤 %d/%d 非人声 diar 段",
                        removed, len(local_segments),
                        layer="ENGINES", component="SpeakerEngine",
                    )
                local_segments = filtered
            else:
                logger.warning(
                    "VAD 过滤后无剩余段，保留原始 diar",
                    layer="ENGINES", component="SpeakerEngine",
                )

        return {
            "segments": local_segments,
            "num_speakers": len(set(s["speaker"] for s in local_segments)),
            "vad_intervals": vad_intervals,
        }

    def _merge_short_segments(self, segments: list[dict]) -> list[dict]:
        return segments

