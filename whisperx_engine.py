import contextlib
import re
from pathlib import Path
from typing import Any, Iterator, Optional, Union

import torch

from .base import BaseModel
from src.common import logger

_PUNCT_SPACE_RE = re.compile(r"\s+([,.!?;:。，！？；：])")

# 功能词集合：切分时不应让这些词成为片段的最后一个词，
# 因为它们语法上必须连接后面的内容。
_FUNC_WORDS = frozenset({
    # 冠词
    "a", "an", "the",
    # 介词
    "to", "of", "in", "for", "with", "at", "by", "from", "on", "into",
    "through", "during", "before", "after", "above", "below", "between",
    "under", "about", "against", "over",
    # 连词
    "and", "but", "or", "nor", "so", "yet",
    # 助动词 / 系动词
    "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had",
    "do", "does", "did",
    "will", "would", "could", "should", "shall", "might", "may", "can",
    # 指示词 / 限定词
    "this", "that", "these", "those",
    "my", "your", "his", "her", "its", "our", "their",
    # 关系代词 / 从属连词
    "who", "which", "whom", "whose",
    "if", "whether", "because", "since", "while", "although", "though",
    "when", "where", "how", "what",
    # 其他常见不宜断尾的词
    "not", "no", "very", "just", "also", "some", "any", "each", "every",
})


def _join_words(words: list[dict]) -> str:
    """将 word token 列表拼回可读文本。

    WhisperX word token 可能带前缀空格（" Hello"）也可能不带（"Hello"），
    统一 strip 后用空格连接，再去掉标点前的多余空格。
    """
    raw = " ".join(w.get("word", "").strip() for w in words if w.get("word", "").strip())
    return _PUNCT_SPACE_RE.sub(r"\1", raw).strip()


@contextlib.contextmanager
def _silence_torch_hub_cache_hit_message() -> Iterator[None]:
    """关掉 torch.hub 命中本地缓存时写的 stderr：\"Using cache found in ...\"。"""
    import torch.hub as _thub

    _orig = _thub._get_cache_or_reload

    def _quiet(
        github,
        force_reload,
        trust_repo,
        calling_fn,
        verbose=True,
        skip_validation=False,
    ):
        return _orig(
            github,
            force_reload,
            trust_repo,
            calling_fn,
            verbose=False,
            skip_validation=skip_validation,
        )

    _thub._get_cache_or_reload = _quiet
    try:
        yield
    finally:
        _thub._get_cache_or_reload = _orig


class WhisperXEngine(BaseModel):
    """WhisperX 语音识别引擎 - Whisper large-v3
    
    完全由引擎控制：
    - 模型选择 (large-v3)
    - 推理参数（语言、对齐等）
    - 设备管理（自动选最优GPU）
    
    用户只需：传入音频 → 获取转写文本与时间戳
    """

    _MODEL_NAME = "large-v3"
    _COMPUTE_TYPE = "float32"  # float16 更快但精度略低，float32 用于最高质量

    _INFERENCE_PARAMS = {
        # 维持较稳健的束搜索，避免过度探索导致重复坍缩。
        "beam_size": 8,
        # 仅 0.0：全程贪心解码，避免高温采样把专名/型号听写成近音错词
        "temperature": [0.0],
        # 拉长音（prolonged phoneme）会产生重复 token 导致压缩比偏高；
        # 2.4 覆盖正常拉长音范围，真实重复刷屏通常 >2.5 仍会被过滤。
        "compression_ratio_threshold": 2.4,
        # 输入为 Demucs 分离后的纯人声，噪底低，Whisper 对弱人声仍可能给出高
        # no_speech 概率导致整段丢弃。降低至 0.35 保留更多边界模糊段。
        "log_prob_threshold": -1.0,
        "no_speech_threshold": 0.35,
        # 说话人句间自然停顿可达 1-2s；原值 1.0s 会误触幻觉防护丢弃含停顿的段。
        "hallucination_silence_threshold": 2.0,
        # 对解码重复做轻度约束，保留真实重复但抑制异常长连刷。
        "repetition_penalty": 1.05,
        "no_repeat_ngram_size": 3,
    }

    def __init__(self, device_id: Optional[int] = None):
        """初始化语音识别引擎。

        Args:
            device_id: GPU 设备 ID（None=自动最优, 0=GPU0, 1=GPU1, -1=CPU）
        """
        super().__init__()
        self.model_name = self._MODEL_NAME
        self._align_cache: dict[str, Any] = {}  # {language_code: (align_model, align_metadata)}

        if device_id is not None:
            if device_id >= 0:
                self.device = f"cuda:{device_id}"
            else:
                self.device = "cpu"

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        """加载 WhisperX 模型资源。

        按基类规则，必须：
        1. 将模型实例赋值给 self.model
        2. 将模型移动到指定设备
        3. 将模型设为 eval 模式
        """
        import whisperx

        local_device = device_id if device_id is not None else self.device

        # 解析设备类型和索引（"cuda:1" → device="cuda", device_index=1）
        if "cuda" in local_device:
            local_device_type = "cuda"
            local_device_index = int(local_device.split(":")[-1]) if ":" in local_device else 0
        else:
            local_device_type = "cpu"
            local_device_index = 0

        with _silence_torch_hub_cache_hit_message():
            self.model = whisperx.load_model(
                self._MODEL_NAME,
                device=local_device_type,
                device_index=local_device_index,
                compute_type=self._COMPUTE_TYPE,
                vad_method="silero",
                # 输入已经是 Demucs 分离后的纯人声轨，无背景音乐干扰。
                # onset/offset 降低以减少漏检（默认 0.500/0.363 对弱人声过于激进）。
                vad_options={"vad_onset": 0.1, "vad_offset": 0.1},
                asr_options={
                    "beam_size": self._INFERENCE_PARAMS["beam_size"],
                    "temperatures": self._INFERENCE_PARAMS["temperature"],
                    "compression_ratio_threshold": self._INFERENCE_PARAMS["compression_ratio_threshold"],
                    "log_prob_threshold": self._INFERENCE_PARAMS["log_prob_threshold"],
                    "no_speech_threshold": self._INFERENCE_PARAMS["no_speech_threshold"],
                    "hallucination_silence_threshold": self._INFERENCE_PARAMS["hallucination_silence_threshold"],
                    "repetition_penalty": self._INFERENCE_PARAMS["repetition_penalty"],
                    "no_repeat_ngram_size": self._INFERENCE_PARAMS["no_repeat_ngram_size"],
                },
            )

        self._loaded_device = local_device
        self._model_source = str(self._MODEL_NAME)
        self._model_cache_path = str(Path("checkpoints/hf_cache").resolve())

    _WHISPERX_SR: int = 16000

    # ── gap-fill：对 ASR 产生的大空白区间用激进参数补充识别 ─────────────────
    _GAP_FILL_THRESHOLD_SEC: float = 2.0    # 超过此时长的空白才触发补充识别
    _GAP_FILL_NO_SPEECH_THRESHOLD: float = 0.1  # 比常规 0.35 更激进，减少漏识别
    _GAP_FILL_MIN_RMS_DB: float = -40.0     # 无已识别 segment 时的兜底静音阈值（极少触发）
    _GAP_FILL_RMS_MARGIN: float = 10.0      # 动态阈值容差：gap 比 segment p10 低超过此值则跳过
    _GAP_FILL_MIN_AVG_LOGPROB: float = -0.3  # gap-fill 段最低平均对数概率，低于此值视为低置信度幻听


    def _fill_asr_gaps(
        self,
        audio: "Any",
        raw_segments: list[dict],
        *,
        total_sec: float,
        forced_language: str | None,
        device: str,
        speech_floor_db: float | None = None,
    ) -> list[dict]:
        """        迭代填补 raw_segments 中 ≥ _GAP_FILL_THRESHOLD_SEC 的空白区间。

        每轮对所有大 gap 用激进 no_speech_threshold + vad_filter=False 补充转写，
        将新 segment 合并后重新检测 gap，直到以下任一条件满足则停止：
          - 本轮没有找到任何新 segment（added == 0）
          - 所有剩余 gap 均已在 attempted 集合中（精确坐标重复）
        不设轮数上限，由终止条件保证收敛。
        """
        import numpy as np
        import whisperx
        from dataclasses import replace as _dc_replace

        if not raw_segments and total_sec < self._GAP_FILL_THRESHOLD_SEC:
            return raw_segments

        transcribe_kw: dict = {}
        if forced_language:
            transcribe_kw["language"] = forced_language

        current = list(raw_segments)

        # 使用调用方传入的动态语音底线阈值，未传入时使用固定兜底值
        _dynamic_threshold = speech_floor_db if speech_floor_db is not None else self._GAP_FILL_MIN_RMS_DB

        # 已尝试过的精确区间，避免对完全相同的区间无限重试。
        # 子区间（坐标不同）允许继续尝试，确保部分填充后的剩余段能被处理。
        attempted: set[tuple[int, int]] = set()

        def _already_attempted(gs: float, ge: float) -> bool:
            key = (round(gs, 2), round(ge, 2))
            return key in attempted

        def _count_active_gaps(segs: list[dict], threshold_db: float) -> int:
            """统计初始 gap 中通过能量预检的数量，以此作为迭代轮数上限。"""
            _win = self._WHISPERX_SR // 2
            count = 0
            pe = 0.0
            candidates: list[tuple[float, float]] = []
            for s in sorted(segs, key=lambda x: float(x.get("start", 0))):
                gs = float(s.get("start", 0))
                if gs - pe >= self._GAP_FILL_THRESHOLD_SEC:
                    candidates.append((pe, gs))
                pe = max(pe, float(s.get("end", 0)))
            if total_sec - pe >= self._GAP_FILL_THRESHOLD_SEC:
                candidates.append((pe, total_sec))
            for gs, ge in candidates:
                s0 = int(gs * self._WHISPERX_SR)
                s1 = int(min(ge, total_sec) * self._WHISPERX_SR)
                chunk = audio[s0 : min(s1, len(audio))].astype(np.float32)
                if len(chunk) < self._WHISPERX_SR:
                    continue
                _wins = [chunk[i : i + _win] for i in range(0, len(chunk), _win) if len(chunk[i : i + _win]) > 0]
                peak = max(20.0 * np.log10(float(np.sqrt(np.mean(w ** 2) + 1e-12))) for w in _wins)
                if peak >= threshold_db:
                    count += 1
            return max(1, count)

        # 轮数 = 初始通过能量预检的 gap 数：每个真实有声 gap 最多处理一次，杜绝子 gap 级联
        _max_rounds = _count_active_gaps(current, _dynamic_threshold)
        _round = 0
        while _round < _max_rounds:
            _round += 1
            sorted_segs = sorted(current, key=lambda s: float(s.get("start", 0)))
            gaps: list[tuple[float, float]] = []
            prev_end = 0.0
            for seg in sorted_segs:
                start = float(seg.get("start", 0))
                if start - prev_end >= self._GAP_FILL_THRESHOLD_SEC:
                    gaps.append((prev_end, start))
                prev_end = max(prev_end, float(seg.get("end", 0)))
            if total_sec - prev_end >= self._GAP_FILL_THRESHOLD_SEC:
                gaps.append((prev_end, total_sec))

            # 只保留从未尝试过的新 gap
            gaps = [(gs, ge) for gs, ge in gaps if not _already_attempted(gs, ge)]
            if not gaps:
                break

            added = 0
            for gap_start, gap_end in gaps:
                s0 = int(gap_start * self._WHISPERX_SR)
                s1 = int(min(gap_end, total_sec) * self._WHISPERX_SR)
                gap_audio = audio[s0 : min(s1, len(audio))]
                if len(gap_audio) < self._WHISPERX_SR:  # < 1s，跳过
                    continue

                # 能量预检：用滑窗最大 RMS（0.5s 步进）而非整体均值
                # 避免"短语音+长尾静音"的 gap 被整体均值拉低而误判为静音
                _win = self._WHISPERX_SR // 2  # 0.5s 窗口
                _fa = gap_audio.astype(np.float32)
                _wins = [_fa[i : i + _win] for i in range(0, len(_fa), _win) if len(_fa[i : i + _win]) > 0]
                _rms_db = max(
                    20.0 * np.log10(float(np.sqrt(np.mean(w ** 2) + 1e-12)))
                    for w in _wins
                )
                attempted.add((round(gap_start, 2), round(gap_end, 2)))
                if _rms_db < _dynamic_threshold:
                    logger.info(
                        "ASR gap fill 跳过静音段: [%.2fs→%.2fs] peak_rms=%.1fdB < threshold=%.1fdB",
                        gap_start, gap_end, _rms_db, _dynamic_threshold,
                        layer="MODEL", component="WhisperXEngine",
                    )
                    continue

                logger.info(
                    "ASR gap fill 第%d轮: [%.2fs→%.2fs] peak_rms=%.1fdB，启动补充识别",
                    _round, gap_start, gap_end, _rms_db,
                    layer="MODEL", component="WhisperXEngine",
                )
                try:
                    # 同时关闭两道过滤：
                    # 1. vad_filter=False：绕过 Silero VAD 预筛选，整段 gap 音频直送 Whisper
                    #    FasterWhisperPipeline.transcribe() 不透传此参数，需直接调底层模型。
                    # 2. no_speech_threshold 调低：减少 Whisper 自身的 no_speech_probability 拒绝
                    fw_kwargs: dict = dict(
                        vad_filter=False,
                        no_speech_threshold=self._GAP_FILL_NO_SPEECH_THRESHOLD,
                    )
                    if forced_language:
                        fw_kwargs["language"] = forced_language
                    _seg_iter, _info = self.model.model.transcribe(
                        gap_audio.astype(np.float32), **fw_kwargs
                    )
                    gap_result = {
                        "language": _info.language,
                        "segments": [
                            {
                                "start": s.start, "end": s.end, "text": s.text,
                                "avg_logprob": s.avg_logprob,
                            }
                            for s in _seg_iter
                        ],
                    }

                    if not gap_result.get("segments"):
                        continue

                    detected_lang = str(gap_result.get("language") or forced_language or "en")
                    if detected_lang not in self._align_cache:
                        try:
                            self._align_cache[detected_lang] = whisperx.load_align_model(
                                language_code=detected_lang, device=device
                            )
                        except Exception:
                            self._align_cache[detected_lang] = None

                    align_entry = self._align_cache.get(detected_lang)
                    if align_entry is not None:
                        align_model, align_meta = align_entry
                        gap_aligned = whisperx.align(
                            gap_result["segments"], align_model, align_meta,
                            gap_audio, device=device,
                        )
                        gap_segs = gap_aligned["segments"]
                    else:
                        gap_segs = gap_result["segments"]

                    for seg in gap_segs:
                        seg["start"] = float(seg.get("start") or 0) + gap_start
                        seg["end"]   = float(seg.get("end")   or 0) + gap_start
                        for w in seg.get("words", []):
                            if w.get("start") is not None:
                                w["start"] = float(w["start"]) + gap_start
                            if w.get("end") is not None:
                                w["end"] = float(w["end"]) + gap_start

                    accepted: list[dict] = []
                    for seg in gap_segs:
                        lp = float(seg.get("avg_logprob") or -1.0)
                        if lp < self._GAP_FILL_MIN_AVG_LOGPROB:
                            logger.info(
                                "ASR gap fill 丢弃低置信段: [%.2fs→%.2fs] avg_logprob=%.2f < %.2f text=%r",
                                float(seg.get("start") or 0), float(seg.get("end") or 0),
                                lp, self._GAP_FILL_MIN_AVG_LOGPROB, seg.get("text", "")[:30],
                                layer="MODEL", component="WhisperXEngine",
                            )
                        else:
                            accepted.append(seg)
                    current.extend(accepted)
                    added += len(accepted)
                    logger.info(
                        "ASR gap fill 第%d轮完成: [%.2fs→%.2fs] 识别 %d 段 / 通过置信度 %d 段",
                        _round, gap_start, gap_end, len(gap_segs), len(accepted),
                        layer="MODEL", component="WhisperXEngine",
                    )
                except Exception as exc:
                    logger.warning(
                        "ASR gap fill 失败 [%.2fs→%.2fs] err=%s",
                        gap_start, gap_end, exc,
                        layer="MODEL", component="WhisperXEngine",
                    )

            if added == 0:
                break  # 本轮无新内容，不再继续

        current.sort(key=lambda s: float(s.get("start", 0)))
        return current

    def _infer_impl(
        self,
        input_data: Union[str, Path],
        language: Optional[str] = None,
    ) -> dict:
        """执行 WhisperX 语音识别推理。

        直接将完整音频交给 WhisperX，由其内置 VAD + 30s 滑窗自行分段处理，
        不做任何手动预切割，消除人工切割引入的边界内容丢失。
        gap-fill 作为安全网，对 VAD 漏检产生的大空白补充识别。

        按基类规则，必须保持无状态：
        - 禁止修改 self.xxx 属性
        - 仅使用局部变量存储中间结果
        - 通过参数接收输入，通过 return 返回结果

        Returns:
            dict，包含：
            - text: 转写文本
            - segments: 句级段落列表，每项包含 start, end, text, words
        """
        import whisperx

        local_audio_path = Path(input_data)
        if not local_audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {local_audio_path}")

        local_device = self._loaded_device
        local_audio = whisperx.load_audio(str(local_audio_path))
        total_sec = len(local_audio) / self._WHISPERX_SR

        forced_language: str | None = language if language else None

        transcribe_kwargs: dict = {}
        if forced_language:
            transcribe_kwargs["language"] = forced_language
        transcribed = self.model.transcribe(local_audio, **transcribe_kwargs)

        detected_lang = str(transcribed.get("language") or "en")

        # 尝试加载 alignment 模型；不可用时降级为 Whisper 原始时间戳
        if detected_lang not in self._align_cache:
            try:
                self._align_cache[detected_lang] = whisperx.load_align_model(
                    language_code=detected_lang,
                    device=local_device,
                )
            except Exception as exc:
                logger.warning(
                    "alignment 模型不可用 lang=%s err=%s — 降级为原始时间戳",
                    detected_lang, exc,
                    layer="MODEL", component="WhisperXEngine",
                )
                self._align_cache[detected_lang] = None

        if self._align_cache[detected_lang] is not None:
            align_model, align_metadata = self._align_cache[detected_lang]
            aligned = whisperx.align(
                transcribed["segments"],
                align_model,
                align_metadata,
                local_audio,
                device=local_device,
            )
            raw_segments: list[dict] = aligned["segments"]
        else:
            raw_segments = transcribed["segments"]

        # 动态语音底线：从已识别 segment RMS 第10百分位推算当前录音的说话电平，
        # 同时用于 gap-fill 能量预检和覆盖率诊断的有声帧判定，确保两处阈值一致。
        import numpy as np
        _seg_rms_list: list[float] = []
        for _seg in raw_segments:
            _s0 = int(float(_seg.get("start", 0)) * self._WHISPERX_SR)
            _s1 = int(float(_seg.get("end", 0)) * self._WHISPERX_SR)
            _chunk = local_audio[_s0: min(_s1, len(local_audio))]
            if len(_chunk) > 0:
                _r = float(np.sqrt(np.mean(_chunk.astype(np.float32) ** 2) + 1e-12))
                _seg_rms_list.append(20.0 * np.log10(_r))
        if _seg_rms_list:
            _speech_floor_db = float(np.percentile(_seg_rms_list, 10)) - self._GAP_FILL_RMS_MARGIN
        else:
            _speech_floor_db = self._GAP_FILL_MIN_RMS_DB
        logger.debug(
            "ASR 动态语音底线: p10=%.1fdB  threshold=%.1fdB",
            float(np.percentile(_seg_rms_list, 10)) if _seg_rms_list else float("nan"),
            _speech_floor_db,
            layer="MODEL", component="WhisperXEngine",
        )

        # 记录 gap-fill 前的初始 gap 数，用于诊断日志对比
        _initial_gaps = 0
        _pe = 0.0
        for _s in sorted(raw_segments, key=lambda x: float(x.get("start", 0))):
            if float(_s.get("start", 0)) - _pe >= self._GAP_FILL_THRESHOLD_SEC:
                _initial_gaps += 1
            _pe = max(_pe, float(_s.get("end", 0)))
        if total_sec - _pe >= self._GAP_FILL_THRESHOLD_SEC:
            _initial_gaps += 1

        # gap fill：对 VAD 漏检产生的大空白以激进参数补充识别
        raw_segments = self._fill_asr_gaps(
            local_audio,
            raw_segments,
            total_sec=total_sec,
            forced_language=forced_language,
            device=local_device,
            speech_floor_db=_speech_floor_db,
        )

        local_segments = []
        for seg in raw_segments:
            local_seg_words = []
            for w in seg.get("words", []):
                local_seg_words.append({
                    "word":  w.get("word", ""),
                    "start": w.get("start"),
                    "end":   w.get("end"),
                })
            self._interpolate_missing_timestamps(
                local_seg_words, seg.get("start", 0), seg.get("end", 0)
            )
            local_segments.append({
                "start": seg.get("start", 0),
                "end":   seg.get("end", 0),
                "text":  seg.get("text", ""),
                "words": local_seg_words,
            })

        local_segments = self._split_multi_sentence_segments(
            local_segments, language=forced_language or "en"
        )
        local_text = " ".join(s["text"] for s in local_segments)

        # ── 覆盖率诊断日志 ────────────────────────────────────────────────────
        # 有声时长（分母）：用识别段 RMS 的 P50（中位数）- 15dB 作为诊断阈值，
        # 与 gap-fill 阈值（P10 - 10dB）不同来源，避免分母被分子直接决定的循环校验。
        # P50 代表典型语音能量，-15dB 容差确保弱语音帧也被计入分母。
        import numpy as np
        _hop = int(0.01 * self._WHISPERX_SR)    # 10ms hop
        _frame = int(0.02 * self._WHISPERX_SR)  # 20ms frame
        _n_frames = max(1, (len(local_audio) - _frame) // _hop + 1)
        if _seg_rms_list:
            _diag_floor_db = float(np.percentile(_seg_rms_list, 50)) - 15.0
        else:
            _diag_floor_db = self._GAP_FILL_MIN_RMS_DB
        _speech_sec = 0.0
        for _i in range(_n_frames):
            _chunk = local_audio[_i * _hop: _i * _hop + _frame].astype(np.float32)
            _rms_db = 20.0 * np.log10(max(float(np.sqrt(np.mean(_chunk ** 2) + 1e-12)), 1e-9))
            if _rms_db >= _diag_floor_db:
                _speech_sec += 0.01

        # 识别时长（分子）：词级时间戳非重叠投影加总，重叠部分只计一次
        _word_dur = 0.0
        _word_end = 0.0  # 已纳入计算的最远词尾，用于去重叠
        _prev_seg_end = 0.0
        for _s in local_segments:
            for _w in _s.get("words", []):
                _ws = _w.get("start")
                _we = _w.get("end")
                if _ws is None or _we is None:
                    continue
                _ws, _we = float(_ws), float(_we)
                if _we <= _word_end:
                    continue  # 完全被已计算区间覆盖，跳过
                _word_dur += _we - max(_ws, _word_end)
                _word_end = _we

        # 残余 gap：扫描最终 segments，统计仍存在的 >=阈值 gap 数量和总时长
        _gaps_left = 0
        _residual_dur = 0.0
        _pe2 = 0.0
        for _s2 in sorted(local_segments, key=lambda x: float(x.get("start", 0))):
            _st2 = float(_s2.get("start", 0))
            if _st2 - _pe2 >= self._GAP_FILL_THRESHOLD_SEC:
                _gaps_left += 1
                _residual_dur += _st2 - _pe2
            _pe2 = max(_pe2, float(_s2.get("end", 0)))
        if total_sec - _pe2 >= self._GAP_FILL_THRESHOLD_SEC:
            _gaps_left += 1
            _residual_dur += total_sec - _pe2

        _speech_sec = round(_speech_sec, 1)
        _word_dur = round(_word_dur, 1)
        _coverage_pct = round(_word_dur / _speech_sec * 100, 1) if _speech_sec > 0 else 0.0
        logger.info(
            "ASR 覆盖诊断: 音频=%.1fs  有声=%.1fs  识别=%.1fs  覆盖率=%.1f%%  gap=%d→%d(%.1fs)  句数=%d",
            total_sec, _speech_sec, _word_dur, _coverage_pct,
            _initial_gaps, _gaps_left, _residual_dur, len(local_segments),
            layer="MODEL", component="WhisperXEngine",
        )

        return {
            "text": local_text.strip(),
            "segments": local_segments,
        }

    @staticmethod
    def _split_multi_sentence_segments(
        segments: list[dict],
        *,
        max_duration: float = 15.0,
        language: str = "en",
    ) -> list[dict]:
        """保留 WhisperX 原始句级边界，修复语义断裂的边界，对超长 segment 内部拆分。

        Phase 1: 检查相邻 segment 接合处的语义完整性，若边界得分过低则合并。
        Phase 2: 对超过 max_duration 的 segment 使用依存句法预测器拆分。
        无 word 列表的 segment 原样保留。
        """
        _BAD_BOUNDARY = -0.5

        predictor = None
        try:
            from .split_predictor import get_predictor
            predictor = get_predictor(language)
        except Exception:
            pass

        def _make_seg(w_list: list[dict]) -> dict:
            return {
                "start": float(w_list[0].get("start") or 0),
                "end":   float(w_list[-1].get("end") or 0),
                "text":  _join_words(w_list),
                "words": list(w_list),
            }

        # 常见英文缩写词尾（不视为句末）
        _ABBREV_WORDS = frozenset({
            "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "vs", "etc",
            "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
            "st", "ave", "blvd", "dept", "approx", "est", "inc", "ltd", "corp",
            "a.m", "p.m", "am", "pm", "no", "vol", "fig", "pp", "ed",
        })

        def _is_sentence_end(word_token: str, next_token: str | None) -> bool:
            """判断当前 word token 是否为真正的句末标点。

            排除规则（任意一条成立则不切）：
            1. ?!/不在排除列表，直接切
            2. 点号(.) 特殊判断：
               a. 当前词去掉末尾标点后是已知缩写 → 不切
               b. 下一词存在且以小写字母开头 → 不切（缩写/数字小数点后续）
               c. 下一词存在且本身以数字开头 → 不切（小数/序号）
            """
            tok = str(word_token).rstrip()
            if tok.endswith(("?", "!")):
                return True
            if not tok.endswith("."):
                return False
            # 以下仅处理 . 的情况
            stem = tok.rstrip(".").lower()
            if stem in _ABBREV_WORDS:
                return False
            # 单字母（a. p. m. 等缩写碎片）
            if len(stem) <= 1:
                return False
            if next_token is not None:
                nxt = str(next_token).lstrip()
                if nxt and nxt[0].islower():
                    return False
                if nxt and nxt[0].isdigit():
                    return False
            return True

        def _punct_split_words(words: list[dict]) -> list[list[dict]]:
            """按句末标点（.?!）切分 word 列表，排除缩写/小写续写情形。

            返回 len>1 的子列表表示成功切分；返回空列表表示无可用切点。
            尾部无标点的残余词并入最后一个有标点的段。
            """
            chunks: list[list[dict]] = []
            buf: list[dict] = []
            for i, w in enumerate(words):
                buf.append(w)
                next_word = words[i + 1].get("word") if i + 1 < len(words) else None
                if _is_sentence_end(str(w.get("word", "")), next_word):
                    chunks.append(buf)
                    buf = []
            if buf and chunks:
                chunks[-1].extend(buf)
            elif buf:
                return []
            return chunks if len(chunks) > 1 else []

        # ── Phase 1: 修复语义断裂的边界 ──────────────────────────────
        repaired: list[dict] = []
        for seg in segments:
            words = list(seg.get("words") or [])
            if not words:
                repaired.append(seg)
                continue

            if repaired:
                prev = repaired[-1]
                prev_words = list(prev.get("words") or [])
                # 拖尾省略号 + 短间隔：说话人迟疑/拉长音后停顿再续，两段属于同一句。
                # 4.0s 覆盖说话人停顿思考的情形（"Chapter 1... [3.5s] playthrough they did"）。
                # 合并时去掉省略号——它是迟疑音的转写标记，保留会干扰翻译模型。
                if (prev_words
                        and prev.get("text", "").rstrip().endswith("...")
                        and float(seg.get("start") or 0) - float(prev.get("end") or 0) < 4.0):
                    last_w = {**prev_words[-1], "word": prev_words[-1].get("word", "").rstrip(".")}
                    repaired[-1] = _make_seg(prev_words[:-1] + [last_w] + words)
                    continue

                # 句末无终止标点 + 极短间隔：WhisperX 在句中切了一刀，下段是同句的延续。
                # 正常句子几乎都以 . ? ! 结尾；缺标点说明当前段是不完整的。
                # 阈值收紧到 1.0s：1s 以内的停顿才视为句中断裂，避免把段落边界当作续句吞掉。
                _prev_tail = prev.get("text", "").rstrip()
                if (prev_words
                        and _prev_tail
                        and _prev_tail[-1] not in ".?!"
                        and float(seg.get("start") or 0) - float(prev.get("end") or 0) < 1.0):
                    repaired[-1] = _make_seg(prev_words + words)
                    continue

                # 检查与前一个有词 segment 的接合处（需要预测器）
                if predictor is not None and prev_words:
                    combined = prev_words + words
                    scores = predictor.score_boundaries(combined)
                    junc = len(prev_words) - 1
                    if junc < len(scores) and scores[junc] < _BAD_BOUNDARY:
                        repaired[-1] = _make_seg(combined)
                        continue

            repaired.append(seg)

        # ── Phase 2: 拆分超长 segment ────────────────────────────────
        # 策略（按优先级）：
        #   1. 按句末标点（.?!）切分 → 可能产生多个子段
        #   2. 仍超长的子段用依存句法再切一刀
        #   3. 仍超长则保留原样，不强制硬切
        result: list[dict] = []
        for seg in repaired:
            words = list(seg.get("words") or [])
            if not words:
                result.append(seg)
                continue

            seg_dur = float(words[-1].get("end") or 0) - float(words[0].get("start") or 0)
            if seg_dur < max_duration:
                result.append(seg)
                continue

            # 第一优先：按标点切
            punct_chunks = _punct_split_words(words)
            candidates: list[list[dict]] = punct_chunks if punct_chunks else [words]

            # 第二优先：对仍超长的子段用依存句法切一刀
            for chunk in candidates:
                chunk_dur = float(chunk[-1].get("end") or 0) - float(chunk[0].get("start") or 0)
                if chunk_dur < max_duration or predictor is None:
                    result.append(_make_seg(chunk))
                    continue

                cut_idx = predictor.best_split_index(chunk, max(1, len(chunk) // 3))
                if cut_idx is not None:
                    result.append(_make_seg(chunk[: cut_idx + 1]))
                    tail = chunk[cut_idx + 1 :]
                    if tail:
                        result.append(_make_seg(tail))
                else:
                    # 第三优先：无可用切点，保留原样
                    result.append(_make_seg(chunk))

        # 最终清理：去除所有 word token 尾部的省略号（句内迟疑标记，对翻译无意义）
        for seg in result:
            dirty = False
            for w in seg.get("words", []):
                word = w.get("word", "")
                if word.endswith("..."):
                    w["word"] = word[:-3]
                    dirty = True
            if dirty:
                seg["text"] = _join_words(seg["words"])

        # 过滤空文本段（省略号清理后所有 token 变空、或 alignment 产出空段）
        non_empty = [s for s in result if str(s.get("text") or "").strip()]
        if len(non_empty) < len(result):
            logger.debug(
                "WhisperX _split_multi_sentence_segments 过滤空文本段 %d 句",
                len(result) - len(non_empty),
                layer="MODEL", component="WhisperXEngine",
            )
        return non_empty

    @staticmethod
    def _interpolate_missing_timestamps(
        words: list[dict],
        seg_start: float,
        seg_end: float,
    ) -> None:
        """原地填补词列表中 start/end 为 None 的项。

        对连续缺失的词块，找前后有效边界后均匀分配时间段。
        边界缺失时用 segment 的 start/end 兜底。
        """
        n = len(words)
        if n == 0:
            return

        i = 0
        while i < n:
            if words[i]["start"] is None or words[i]["end"] is None:
                # 找到连续缺失块的起止索引
                block_start = i
                while i < n and (words[i]["start"] is None or words[i]["end"] is None):
                    i += 1
                block_end = i  # 不含

                # 确定时间范围边界
                t_start = words[block_start - 1]["end"] if block_start > 0 else seg_start
                t_end = words[block_end]["start"] if block_end < n else seg_end

                # 均匀分配
                count = block_end - block_start
                slot = (t_end - t_start) / count
                for j, idx in enumerate(range(block_start, block_end)):
                    words[idx]["start"] = round(t_start + j * slot, 3)
                    words[idx]["end"] = round(t_start + (j + 1) * slot, 3)
            else:
                i += 1

    def _release_resources(self) -> None:
        """释放 WhisperX 模型资源。

        按基类规则，执行框架特定的清理操作。
        基类已处理 _is_loaded 状态标记，无需在此重置。
        """
        if self.model is not None:
            del self.model

        self._align_cache.clear()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
