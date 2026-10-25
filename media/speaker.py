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
    
    接口地址：engines.SpeakerEngine
    
    输入（data 为 JSON 对象）：
      init：构造参数对象，可省略。
      kwargs：推理参数对象，按下方参数填写。
      args：位置参数数组，可省略；与 kwargs 对应同一套推理参数，不重复填写。
    
    构造参数（data.init）：
      device_id：Optional[int]；可省略，默认 None。
    
    构造说明：
    初始化说话人分离引擎。
    
    Args:
        device_id: GPU 设备 ID（None=自动最优, 0=GPU0, 1=GPU1, -1=CPU）
    
    推理参数（data.kwargs）：
      input_data：Union[str, Path]；必填。
      num_speakers：Optional[int]；可省略，默认 None。
      min_speakers：Optional[int]；可省略，默认 None。
      max_speakers：Optional[int]；可省略，默认 None。
    
    返回值：
      dict
      普通值直接返回；图像、数组和张量返回引擎域文件引用，可传给后续引擎还原。
    
    执行约定：
      本域内串行完成加载、推理和资源释放；失败返回 execution_failed。
      call_id 可选，用于业务调用去重与取消；不传时采用内核 message_id。
      job_id、attempt、step 为可选审计字段。模型依赖与权重在实际调用时检查。
    """

    ENV = 'speech'
    HEAVY_INFERENCE = True   # 载权重上 GPU:仅管线上下文可用(base 闸 + 纪律测试对拍)

    _MODEL_NAME = "speaker-diarization-3.1"
    _TARGET_SAMPLE_RATE = 16000

    _INFERENCE_PARAMS = {
        "min_speakers": None,
        "max_speakers": None,
    }

    # **Pyannote 3.1 官方默认超参数**(config.yaml 原值,显式写出防上游默认漂移)。
    # 曾调成 min_duration_off=0.5 / min_cluster_size=25 压幻影说话人,副作用是合并 0.5s 内的换人、吞无停顿短插话;
    # 实测官方默认换人点召回更高(fb263054 57 vs 51 / 81)。幻影说话人改由 S02 在 diar ∩ 说话片段后收口
    # (units.speaker_tracks.split_phantoms / absorb_phantoms),不在此调参。
    _DIARIZATION_PARAMS = {
        "clustering": {
            "method": "centroid",
            "min_cluster_size": 12,
            "threshold": 0.7045654963945799,
        },
        "segmentation": {
            "min_duration_off": 0.0,
        },
    }

    # 后处理：短于此时长的说话人段合并到最近主说话人（双重保险）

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
        from .pyannote_weights import loading_context

        local_device = device_id if device_id is not None else self.device

        def _load():
            # pyannote 遇仓不可达/gated 未授权会 print 后 **return None** 而非抛——须显式判,否则被当成功
            with loading_context():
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
        from .vad import SileroVadEngine, speech_ratio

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


        # VAD 过滤：剔除语音占比 < 30% 的段（Demucs 分离不干净残留的背景乐/噪声）
        with SileroVadEngine() as vad:
            vad_intervals = vad.timestamps(local_audio_path)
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

