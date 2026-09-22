"""语音活动检测（VAD）工具：以整段音频为输入，返回人声时间区间。
(自 src/common/vad.py 移植,业务逻辑零改动,仅换 logger import。)

提供两个函数：
- get_speech_timestamps: 对音频文件运行 silero-vad，返回人声 [(start, end), ...]
- speech_ratio: 计算给定时间段与人声区间的重叠占比（用于逐段音乐检测）
"""
from __future__ import annotations

from pathlib import Path

from atelier_core.core import logger


def get_speech_timestamps(audio_path: Path, sampling_rate: int = 16000) -> list[tuple[float, float]]:
    """对音频文件运行 silero-vad，返回人声区间列表（秒）。

    失败时返回空列表，调用方应将空列表视为"无 VAD 数据"而非"无人声"，
    保持降级行为（不过滤任何段）。
    """
    # 进度走 SSE 实时(logger.progress:不落 hub_logs、不进控制台;key 前端原地刷同一行、
    # done=True 清行)。VAD 被多个步骤反复调用,完成行若落库=黑匣子噪音;结果由返回值驱动,
    # 无需持久。仅**失败**留 warning 进黑匣子(失败要留档)。
    try:
        from silero_vad import load_silero_vad, read_audio, get_speech_timestamps as _get_ts  # type: ignore[import]
        logger.progress("VAD 分析中: %s" % Path(audio_path).name,
                        layer="ENGINES", component="VAD", key="vad")
        model = load_silero_vad()
        wav = read_audio(str(audio_path), sampling_rate=sampling_rate)
        # min_silence_duration_ms=300(silero 默认仅 100):默认 100ms 停顿就切一刀,把连贯语句/唱腔
        # 剁成一堆 1-2s 碎段(实测某样本 588 段、中位 2.3s、<2s 占 40%)——碎段既拖累唱说判别(clip 级
        # BEATs 在短窗上准确率骤降),又让归属/SHAS 拿到过碎材料。提到 300ms 只合并**句内换气级**短停顿
        # (中位→4.1s、<2s→13%),不动句间真停顿;再大(≥500ms)会把整段话并成 20-30s 巨块反伤归属,故取 300。
        ts = _get_ts(wav, model, sampling_rate=sampling_rate, return_seconds=True,
                     min_silence_duration_ms=300)
        intervals = [(float(t["start"]), float(t["end"])) for t in ts]
        logger.progress(
            "VAD 完成: %d 段人声 总时长 %.1fs" % (
                len(intervals), sum(e - s for s, e in intervals)),
            layer="ENGINES", component="VAD", key="vad", frac=1.0, done=True)
        return intervals
    except Exception as exc:
        logger.progress("", layer="ENGINES", component="VAD", key="vad", done=True)   # 清 live 行
        logger.warning("silero-vad 不可用，跳过 VAD 过滤 err=%s", exc, layer="ENGINES")
        return []


def speech_prob_means(audio_path: Path, spans: list[tuple[float, float]], sampling_rate: int = 16000,
                      context: float = 0.5) -> list[float]:
    """每个 ``[start, end]``(秒)内 silero-vad **逐帧人声概率**的均值(0–1)。

    与 ``get_speech_timestamps`` 不同:那是整段合并后的区间(min_silence 300ms 会把短非人声并进人声区),
    这里给**逐帧原始概率**,用于判定短片段是否真人声(如"未认领有声段"是人声还是气声/杂音)。
    silero 为有状态 RNN:每段 reset 后从 ``start - context`` 起逐 512 样本(16k≈32ms)喂入,只统计起点落在段内的帧;
    段短于一帧则取覆盖段首的那一帧。**失败显式抛错**(调用方据此做丢弃/归属决策,不能静默当"无人声")。"""
    from silero_vad import load_silero_vad, read_audio  # type: ignore[import]  # noqa: PLC0415

    if not spans:
        return []
    model = load_silero_vad()
    wav = read_audio(str(audio_path), sampling_rate=sampling_rate)
    win = 512
    out: list[float] = []
    for a, b in spans:
        if b <= a:
            raise ValueError(f"speech_prob_means 区间非法:[{a},{b}]")
        model.reset_states()
        c0 = max(0, int((a - context) * sampling_rate))
        c1 = min(len(wav), int(b * sampling_rate))
        a_i = int(a * sampling_rate)
        probs, last = [], None
        for i in range(c0, max(c0, c1 - win) + 1, win):
            chunk = wav[i:i + win]
            if chunk.shape[0] < win:
                break
            p = float(model(chunk, sampling_rate).item())
            if i >= a_i:
                probs.append(p)
            elif i + win > a_i:
                last = p                     # 覆盖段首的帧(段短于一帧时兜这一帧)
        if not probs and last is None:
            raise RuntimeError(f"speech_prob_means 区间 [{a:.3f},{b:.3f}] 无可评估帧(音频长 {len(wav) / sampling_rate:.2f}s)")
        out.append(float(sum(probs) / len(probs)) if probs else float(last))
    return out


VAD_FRAME = 512              # silero 16kHz 帧长(样本)≈32ms


def speech_frame_probs(wav: "np.ndarray", sampling_rate: int = 16000) -> tuple["np.ndarray", float]:
    """**整轨** silero 逐帧人声概率 → ``(probs, frame_sec)``,第 k 帧覆盖 ``[k·frame_sec, (k+1)·frame_sec)``。

    与 ``speech_prob_means``(按区间逐段 reset、只收文件)不同:整轨数组**顺序**喂入(有状态 RNN 只 reset 一次),
    供调用方对任意区间自取说话帧占比(见 units.voice_segment.speech_frame_ratio)。末尾不足一帧的样本不评估。
    **失败显式抛错**(不静默当"无人声")。"""
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from silero_vad import load_silero_vad  # type: ignore[import]  # noqa: PLC0415

    if sampling_rate != 16000:
        raise ValueError(f"speech_frame_probs 仅支持 16kHz(silero 512 样本帧口径),收到 {sampling_rate}")
    x = torch.from_numpy(np.ascontiguousarray(wav, dtype="float32"))
    model = load_silero_vad()
    model.reset_states()
    with torch.no_grad():
        probs = [float(model(x[i:i + VAD_FRAME], sampling_rate).item())
                 for i in range(0, x.shape[0] - VAD_FRAME + 1, VAD_FRAME)]
    return np.asarray(probs, dtype="float32"), VAD_FRAME / sampling_rate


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
