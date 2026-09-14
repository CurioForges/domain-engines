"""重叠语音检测引擎（Overlapped Speech Detection）。
(自 src/engines/overlap_detection_engine.py 移植,业务逻辑零改动,仅换 logger/base import。)

使用 pyannote segmentation-3.0 直接从音频逐帧判定同时说话人数，
输出声学层面真实的「2 人重叠」区间，不依赖 diar 的全局聚类标签。

用途：作为重叠分离的声学闸门——只对声学确认有 2 人重叠的区做 SS 分离，
过滤 diar 边界抖动产生的假重叠区。

模型特性：powerset 编码每帧上限 2 人（physically 同一瞬间最多 2 人可分离），
因此声学上永不输出 3 人重叠——任何 diar 的 >2 重叠区都得不到声学支持而被拒。

segmentation-3.0 是 diarization-3.1 的内部依赖，S02 跑完说话人分离后必已缓存，
经基类 load_local_first 本地直载（不需要 HuggingFace token）；本地缺失才联网兜底（gated，需 token）。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Union

import torch

from atelier_core.core import logger
from ..base import BaseModel, load_local_first, models_dir


class OverlapDetectionEngine(BaseModel):
    """pyannote segmentation-3.0 声学重叠检测，输出 2 人重叠区间。"""
    HEAVY_INFERENCE = True   # 载权重上 GPU:仅管线上下文可用(base 闸 + 纪律测试对拍)

    _MODEL_NAME   = "pyannote/segmentation-3.0"
    _STEP         = 2.5     # 滑窗步长（秒）
    _DURATION     = 10.0    # 模型窗口时长（秒）
    _THRESHOLD    = 0.5     # 单说话人通道激活阈值
    _MIN_OVERLAP  = 0.08    # 重叠区最短时长（秒），低于此忽略

    def __init__(self, device_id: Optional[int] = None) -> None:
        super().__init__()
        self.model_name = self._MODEL_NAME
        if device_id is not None:
            self.device = f"cuda:{device_id}" if device_id >= 0 else "cpu"

    # ── 加载 ──────────────────────────────────────────────────────────────────

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        from pyannote.audio import Model

        cache = str(Path(os.environ.get("HF_HUB_CACHE", str(models_dir() / "hf_cache"))).resolve())
        local_device = str(device_id if device_id is not None else self.device)

        def _load():
            # pyannote 遇仓不可达/gated 未授权会 print 后 **return None** 而非抛——须显式判,否则被当成功
            m = Model.from_pretrained(
                self._MODEL_NAME, use_auth_token=os.environ.get("HUGGINGFACE_TOKEN", "").strip() or None)
            if m is None:
                raise RuntimeError(f"pyannote Model.from_pretrained 返回 None: {self._MODEL_NAME}")
            return m

        # 本地优先:diarization-3.1 已缓存 segmentation-3.0 → 离线直载免 token;缺才联网(gated,需 token)
        self.model = load_local_first(_load, desc="pyannote segmentation-3.0")
        if "cuda" in local_device and torch.cuda.is_available():
            self.model.to(torch.device(local_device))

        self._model_source     = self._MODEL_NAME
        self._model_cache_path = cache

    # ── 推理 ──────────────────────────────────────────────────────────────────

    def _infer_impl(
        self,
        input_data: Union[str, Path],
    ) -> dict:
        """检测音频中所有声学 2 人重叠区间。

        Returns:
            {"overlap_intervals": [(start, end), ...]}  按时间排序
        """
        from pyannote.audio import Inference

        local_path = Path(input_data)
        if not local_path.exists():
            raise FileNotFoundError(f"音频文件不存在: {local_path}")

        inf = Inference(self.model, step=self._STEP)
        pred = inf(str(local_path))
        data = pred.data                      # (W 窗口, F 帧/窗, 3 说话人激活)
        n_win, n_frame, _ = data.shape
        frame_dur = self._DURATION / n_frame

        # 每窗只取中央 step 区间的帧（与步长对齐，避免边缘不可靠 + 窗间重复）
        lo = (self._DURATION - self._STEP) / 2.0
        hi = (self._DURATION + self._STEP) / 2.0

        times: list[float] = []
        counts: list[int] = []
        for w in range(n_win):
            base = w * self._STEP
            for f in range(n_frame):
                t_in = f * frame_dur
                if lo <= t_in < hi:
                    times.append(base + t_in)
                    counts.append(int((data[w, f, :] > self._THRESHOLD).sum()))

        # 合并连续的 count>=2 帧为区间
        intervals: list[tuple[float, float]] = []
        start: Optional[float] = None
        for i in range(len(counts)):
            if counts[i] >= 2 and start is None:
                start = times[i]
            elif counts[i] < 2 and start is not None:
                intervals.append((start, times[i]))
                start = None
        if start is not None:
            intervals.append((start, times[-1]))

        intervals = [(s, e) for s, e in intervals if e - s >= self._MIN_OVERLAP]
        total = sum(e - s for s, e in intervals)
        logger.info(
            "声学重叠检测完成 区间=%d 总时长=%.1fs",
            len(intervals), total,
            layer="ENGINES", component="OverlapDetectionEngine",
        )
        return {"overlap_intervals": intervals}

    # ── 上下文 / 释放 ──────────────────────────────────────────────────────────

    def _get_inference_context(self):
        return torch.no_grad()

