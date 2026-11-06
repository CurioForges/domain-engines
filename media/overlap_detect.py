"""重叠语音检测引擎(Overlapped Speech Detection):pyannote/segmentation-3.0 + 官方 OverlappedSpeechDetection 管线。

两人及以上同时说话的时段 → ``[(start, end)]``(秒)。与说话人分离(diarization)无关的独立检测:不聚类、不给身份,
只回答"哪里有多人同时说"。超参取模型卡官方值 ``min_duration_on = min_duration_off = 0.0``(不填短缝、不丢短段)。
video 管线重叠区续接(units.overlap_stitch)以此为输入,已在真实任务上验证(接缝 48/48 延续、输出轨残留重叠 0)。
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional, Union


logger = logging.getLogger(__name__)
from ..base import BaseModel, load_local_first, models_dir


class OverlapDetectEngine(BaseModel):
    """重叠语音检测:音频文件 → 多人同时说话时段。
    
    接口地址：engines.OverlapDetectEngine
    
    输入（data 为 JSON 对象）：
      init：构造参数对象，可省略。
      kwargs：推理参数对象，按下方参数填写。
      args：位置参数数组，可省略；与 kwargs 对应同一套推理参数，不重复填写。
    
    构造参数（data.init）：
      device_id：Optional[int]；可省略，默认 None。
    
    推理参数（data.kwargs）：
      input_data：Union[str, Path]；必填。
      可接收额外关键字参数，具体行为见本引擎说明。
    
    参数与结果说明：
    音频文件(任意采样率/声道,内部转 16k 单声道)→ ``{"overlaps": [(start, end)], "duration": 秒}``。
    
    返回值：
      dict
      普通值直接返回；图像、数组和张量返回引擎域文件引用，可传给后续引擎还原。
    
    执行约定：
      本域内串行完成加载、推理和资源释放；失败返回 execution_failed。
      call_id 可选，用于业务调用去重与取消；不传时采用内核 message_id。
      job_id、attempt、step 为可选审计字段。模型依赖与权重在实际调用时检查。
    """
    HEAVY_INFERENCE = True   # 载权重上 GPU:仅管线上下文可用(base 闸 + 纪律测试对拍)
    ENV = 'speech'

    _MODEL_NAME = "segmentation-3.0"
    _SAMPLE_RATE = 16000
    _OSD_PARAMS = {"min_duration_on": 0.0, "min_duration_off": 0.0}   # 模型卡官方超参(显式写出防上游默认漂移)

    def __init__(self, device_id: Optional[int] = None) -> None:
        super().__init__()
        self.model_name = self._MODEL_NAME
        if device_id is not None:
            self.device = f"cuda:{device_id}" if device_id >= 0 else "cpu"

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        import torch
        from pyannote.audio import Model
        from pyannote.audio.pipelines import OverlappedSpeechDetection

        local_device = device_id if device_id is not None else self.device
        from .pyannote_weights import loading_context

        def _load():
            # pyannote 遇仓不可达/gated 未授权会 print 后 **return None** 而非抛——须显式判,否则被当成功
            with loading_context():
                m = Model.from_pretrained("pyannote/segmentation-3.0",
                                          use_auth_token=os.environ.get("HUGGINGFACE_TOKEN", "").strip() or None)
            if m is None:
                raise RuntimeError("pyannote Model.from_pretrained 返回 None: segmentation-3.0")
            return m

        def _require_token() -> None:
            if not os.environ.get("HUGGINGFACE_TOKEN", "").strip():
                raise ValueError(
                    "本地无 segmentation-3.0 缓存,兜底下载需 HuggingFace token。\n"
                    "在 .env 的 HUGGINGFACE_TOKEN 中配置(组装点 config.load 会载入)。\n"
                    "接受协议:https://huggingface.co/pyannote/segmentation-3.0")

        seg = load_local_first(_load, fetch=_require_token, desc="pyannote 重叠语音检测")
        self.model = OverlappedSpeechDetection(segmentation=seg)
        self.model.instantiate(self._OSD_PARAMS)
        if local_device != "cpu":
            self.model.to(torch.device(local_device))
        self._model_source = "pyannote/segmentation-3.0"
        self._model_cache_path = str(Path(os.environ.get("HF_HUB_CACHE", str(models_dir() / "hf_cache"))).resolve())

    def _infer_impl(self, input_data: Union[str, Path], **_kwargs) -> dict:
        """音频文件(任意采样率/声道,内部转 16k 单声道)→ ``{"overlaps": [(start, end)], "duration": 秒}``。"""
        import librosa
        import torch

        p = Path(input_data)
        if not p.exists():
            raise FileNotFoundError(f"OSD: 音频不存在 {p}")
        y = librosa.load(str(p), sr=self._SAMPLE_RATE, mono=True)[0]
        tl = self.model({"waveform": torch.from_numpy(y)[None], "sample_rate": self._SAMPLE_RATE}).get_timeline().support()
        overlaps = [(float(s.start), float(s.end)) for s in tl]
        logger.info("OSD %s:重叠 %d 处 共 %.1fs", p.name, len(overlaps), sum(b - a for a, b in overlaps), extra={'layer': "ENGINES", 'component': "OverlapDetectEngine"})
        return {"overlaps": overlaps, "duration": len(y) / self._SAMPLE_RATE}
