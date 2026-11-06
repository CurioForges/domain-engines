"""语音活动检测(VAD):silero-vad,CPU 轻引擎 ``SileroVadEngine``。
(自 src/common/vad.py 移植;2026-09-27 按铁律 5「引擎按设备分级,一律不常驻」封装为 CPU_ONLY 引擎类——
此前是模块函数每次现载模型,无从分级、不受基类生命周期管辖。算法与参数零改动。)

- ``SileroVadEngine.timestamps(audio_path)``:整段音频 → 人声区间 ``[(start, end), ...]``(秒);
- ``SileroVadEngine.frame_probs(wav)``:整轨逐帧人声概率 ``(probs, frame_sec)``;
- ``speech_ratio``:纯计算(区间与人声区间的重叠占比),不载模型,保持模块函数。

失败与"没有人声"严格分开:推理失败直接抛错;正常跑完一段都没检出 = 没有人声,``speech_ratio`` 得 0。

用法:一个步骤内的多次调用放进同一个 ``with``(子进程只起一次),用完即释放::

    with SileroVadEngine() as vad:
        iv = vad.timestamps(path)
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)
from ..base import BaseModel

VAD_FRAME = 512              # silero 16kHz 帧长(样本)≈32ms


class SileroVadEngine(BaseModel):
    """silero-vad 人声检测。CPU 推理(模型 ~2MB),子进程屏蔽 GPU;同一 with 内多次调用复用一次载入。
    
    接口地址：engines.SileroVadEngine
    
    输入（data 为 JSON 对象）：
      init：构造参数对象，可省略。
      kwargs：推理参数对象，按下方参数填写。
      args：位置参数数组，可省略；与 kwargs 对应同一套推理参数，不重复填写。
    
    构造参数（data.init）：
      无额外参数。
    
    推理参数（data.kwargs）：
      op：str；必填。
      可接收额外关键字参数，具体行为见本引擎说明。
    
    返回值：
      Any
      普通值直接返回；图像、数组和张量返回引擎域文件引用，可传给后续引擎还原。
    
    执行约定：
      本域内串行完成加载、推理和资源释放；失败返回 execution_failed。
      call_id 可选，用于业务调用去重与取消；不传时采用内核 message_id。
      job_id、attempt、step 为可选审计字段。模型依赖与权重在实际调用时检查。
    """

    ENV = 'hf4-media'

    CPU_ONLY = True
    RAM_GB = 1.2                 # 实测子进程峰值 RSS:8 分钟轨 0.64G / 25 分钟轨 1.14G(随整轨音频长度增长)

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        from silero_vad import load_silero_vad  # type: ignore[import]
        self.model = load_silero_vad()
        self._model_source = "silero-vad"

    def _describe_model(self) -> str:
        return "silero-vad"

    # ── 调用口(父进程侧,经基类 infer → 子进程 RPC)────────────────────────────
    def timestamps(self, audio_path: str | Path, sampling_rate: int = 16000) -> list[tuple[float, float]]:
        """整段音频 → 人声区间(秒)。推理失败返回空列表:调用方把空列表当"无 VAD 数据"而非"无人声",
        保持降级(不过滤任何段)——与移植前语义一致。"""
        return self.infer(op="timestamps", audio_path=str(audio_path), sampling_rate=sampling_rate)

    def frame_probs(self, wav: Any, sampling_rate: int = 16000) -> tuple[Any, float]:
        """**整轨** 逐帧人声概率 → ``(probs, frame_sec)``,第 k 帧覆盖 ``[k·frame_sec, (k+1)·frame_sec)``。
        整轨数组**顺序**喂入(有状态 RNN 只 reset 一次),供调用方对任意区间自取说话帧占比
        (见 units.voice_segment.speech_frame_ratio)。末尾不足一帧的样本不评估。**失败显式抛错**。"""
        return self.infer(op="frame_probs", wav=wav, sampling_rate=sampling_rate)

    def _infer_impl(self, op: str, **kw: Any) -> Any:  # type: ignore[override]
        if self.model is None:
            raise RuntimeError("SileroVadEngine 未加载(请在 with 内调用)")
        if op == "timestamps":
            return self._timestamps(kw["audio_path"], int(kw.get("sampling_rate", 16000)))
        if op == "frame_probs":
            return self._frame_probs(kw["wav"], int(kw.get("sampling_rate", 16000)))
        raise ValueError(f"SileroVadEngine 未知操作 op={op!r}")

    def _timestamps(self, audio_path: str, sampling_rate: int) -> list[tuple[float, float]]:
        # 进度走 SSE 实时(logger.progress:不落 hub_logs、不进控制台;key 前端原地刷同一行、
        # done=True 清行)。VAD 被多个步骤反复调用,完成行若落库=黑匣子噪音;结果由返回值驱动,
        # 无需持久。**失败直接抛**:空列表只表示"跑完了、没有人声",不能拿它兜失败(否则调用方会把失败当没人声或反之)。
        try:
            from silero_vad import read_audio, get_speech_timestamps as _get_ts  # type: ignore[import]
            logger.info("VAD 分析中: %s" % Path(audio_path).name, extra={'ephemeral': True, 'layer': "ENGINES", 'component': "VAD", 'key': "vad"})
            wav = read_audio(str(audio_path), sampling_rate=sampling_rate)
            # min_silence_duration_ms=300(silero 默认仅 100):默认 100ms 停顿就切一刀,把连贯语句/唱腔
            # 剁成一堆 1-2s 碎段(实测某样本 588 段、中位 2.3s、<2s 占 40%)——碎段既拖累唱说判别(clip 级
            # BEATs 在短窗上准确率骤降),又让归属/SHAS 拿到过碎材料。提到 300ms 只合并**句内换气级**短停顿
            # (中位→4.1s、<2s→13%),不动句间真停顿;再大(≥500ms)会把整段话并成 20-30s 巨块反伤归属,故取 300。
            ts = _get_ts(wav, self.model, sampling_rate=sampling_rate, return_seconds=True,
                         min_silence_duration_ms=300)
            intervals = [(float(t["start"]), float(t["end"])) for t in ts]
            logger.info("VAD 完成: %d 段人声 总时长 %.1fs" % (
                    len(intervals), sum(e - s for s, e in intervals)), extra={'ephemeral': True, 'layer': "ENGINES", 'component': "VAD", 'key': "vad", 'frac': 1.0, 'done': True})
            return intervals
        except Exception as exc:
            logger.info("", extra={'ephemeral': True, 'layer': "ENGINES", 'component': "VAD", 'key': "vad", 'done': True})   # 清 live 行
            raise RuntimeError(f"silero-vad 推理失败:{audio_path}") from exc

    def _frame_probs(self, wav: Any, sampling_rate: int) -> tuple[Any, float]:
        import numpy as np  # noqa: PLC0415
        import torch  # noqa: PLC0415

        if sampling_rate != 16000:
            raise ValueError(f"frame_probs 仅支持 16kHz(silero 512 样本帧口径),收到 {sampling_rate}")
        x = torch.from_numpy(np.ascontiguousarray(wav, dtype="float32"))
        self.model.reset_states()
        with torch.no_grad():
            probs = [float(self.model(x[i:i + VAD_FRAME], sampling_rate).item())
                     for i in range(0, x.shape[0] - VAD_FRAME + 1, VAD_FRAME)]
        return np.asarray(probs, dtype="float32"), VAD_FRAME / sampling_rate


def speech_ratio(start: float, end: float, intervals: list[tuple[float, float]]) -> float:
    """计算 [start, end] 区间内人声占比（0.0–1.0）。

    ``intervals`` = VAD 检出的人声区间;为空 = 整段没有人声 → 0.0(VAD 失败由 ``timestamps`` 抛错,不会走到这里)。
    """
    dur = end - start
    if dur <= 0 or not intervals:
        return 0.0
    overlap = sum(
        max(0.0, min(end, ve) - max(start, vs))
        for vs, ve in intervals
        if vs < end and ve > start
    )
    return overlap / dur
