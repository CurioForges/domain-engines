from .base import BaseModel
from typing import Optional, Union
from pathlib import Path
import torch


class SpeakerEngine(BaseModel):
    """Pyannote 说话人分离引擎。

    完全由引擎控制：
    - 模型选择 (speaker-diarization-3.1)
    - 推理参数（说话人数控制等）
    - 设备管理（自动选最优GPU）

    用户只需：传入音频 → 获取说话人标注
    """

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
        import os
        from pyannote.audio import Pipeline

        local_device = device_id if device_id is not None else self.device

        from src.common.config import get_hf_token
        local_token = get_hf_token()
        if not local_token:
            raise ValueError(
                "HuggingFace token not found.\n"
                "在 config.toml [huggingface] token 或环境变量 HUGGINGFACE_TOKEN 中配置。\n"
                "获取 token：https://huggingface.co/settings/tokens\n"
                "接受协议：https://huggingface.co/pyannote/speaker-diarization-3.1"
            )

        self.model = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=local_token
        )

        if local_device != "cpu":
            self.model.to(torch.device(local_device))

        # 覆盖超参数以减少 ghost speaker 误判
        self.model.instantiate(self._DIARIZATION_PARAMS)

        self._model_source = "pyannote/speaker-diarization-3.1"
        self._model_cache_path = str(Path(os.environ.get("HF_HUB_CACHE", "checkpoints/hf_cache")).resolve())

    def _infer_impl(
        self,
        input_data: Union[str, Path],
        num_speakers: Optional[int] = None,
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None,
    ) -> dict:
        """执行说话人分离推理。

        按基类规则，必须保持无状态：
        - 禁止修改 self.xxx 属性
        - 仅使用局部变量存储中间结果
        - 通过参数接收输入，通过 return 返回结果

        Args:
            input_data: 音频文件路径（str 或 Path）
            num_speakers: 已知说话人数（可选）
            min_speakers: 最少说话人数（可选）
            max_speakers: 最多说话人数（可选）

        Returns:
            dict，包含 segments 列表，每项包含 start, end, speaker
        """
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

        # 将短于阈值的 ghost segment 合并到时间上最近的主说话人段
        local_segments = self._merge_short_segments(local_segments)

        return {
            "segments": local_segments,
            "num_speakers": len(set(s["speaker"] for s in local_segments)),
        }

    def _merge_short_segments(self, segments: list[dict]) -> list[dict]:
        """将过短的 ghost segment 归入时间上最近的长段说话人。"""
        if not segments:
            return segments
        threshold = self._MIN_SEGMENT_SEC
        # 找出所有长段，构成"锚点"说话人集合
        long_segs = [s for s in segments if s["end"] - s["start"] >= threshold]
        if not long_segs:
            return segments  # 全部都是短段，不做合并
        result = []
        for seg in segments:
            if seg["end"] - seg["start"] >= threshold:
                result.append(seg)
                continue
            # ghost segment：找时间上最近的长段中点
            seg_mid = (seg["start"] + seg["end"]) / 2.0
            nearest = min(long_segs, key=lambda s: abs((s["start"] + s["end"]) / 2.0 - seg_mid))
            result.append({**seg, "speaker": nearest["speaker"]})
        return result

    def _release_resources(self) -> None:
        """释放 Pyannote 模型资源。

        按基类规则，执行框架特定的清理操作。
        基类已处理 _is_loaded 状态标记，无需在此重置。
        """
        if self.model is not None:
            del self.model

        if torch.cuda.is_available():
            torch.cuda.empty_cache()