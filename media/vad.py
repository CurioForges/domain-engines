"""语音活动检测（VAD）工具：以整段音频为输入，返回人声时间区间。
(自 src/common/vad.py 移植,业务逻辑零改动,仅换 logger import。)

提供两个函数：
- get_speech_timestamps: 对音频文件运行 silero-vad，返回人声 [(start, end), ...]
- speech_ratio: 计算给定时间段与人声区间的重叠占比（用于逐段音乐检测）
"""
from __future__ import annotations

from pathlib import Path

from ... import logger


def get_speech_timestamps(audio_path: Path, sampling_rate: int = 16000) -> list[tuple[float, float]]:
    """对音频文件运行 silero-vad，返回人声区间列表（秒）。

    失败时返回空列表，调用方应将空列表视为"无 VAD 数据"而非"无人声"，
    保持降级行为（不过滤任何段）。
    """
    try:
        from silero_vad import load_silero_vad, read_audio, get_speech_timestamps as _get_ts  # type: ignore[import]
        model = load_silero_vad()
        wav = read_audio(str(audio_path), sampling_rate=sampling_rate)
        ts = _get_ts(wav, model, sampling_rate=sampling_rate, return_seconds=True)
        intervals = [(float(t["start"]), float(t["end"])) for t in ts]
        logger.info(
            "VAD 完成: %d 段人声 总时长 %.1fs",
            len(intervals), sum(e - s for s, e in intervals),
            layer="ENGINES",
        )
        return intervals
    except Exception as exc:
        logger.warning("silero-vad 不可用，跳过 VAD 过滤 err=%s", exc, layer="ENGINES")
        return []


def speech_ratio(start: float, end: float, intervals: list[tuple[float, float]]) -> float:
    """计算 [start, end] 区间内人声占比（0.0–1.0）。

    intervals 为空时返回 1.0（保守：不过滤），而非 0.0（过激：全部丢弃）。
    """
    dur = end - start
    if dur <= 0 or not intervals:
        return 1.0
    overlap = sum(
        max(0.0, min(end, ve) - max(start, vs))
        for vs, ve in intervals
        if vs < end and ve > start
    )
    return overlap / dur
