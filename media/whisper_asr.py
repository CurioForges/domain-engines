"""WhisperEngine: openai-whisper 全文件单次推理 ASR 引擎。
(自 src/engines/whisper_engine.py 移植,业务逻辑零改动,仅换 logger/base import。)

  - 使用 openai-whisper 官方库
  - 整条人声音轨一次性送入，无分段切割
  - 分段策略与 openai-whisper 一致（按标点切分，保留大小写和标点）
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Optional, Union

logger = logging.getLogger(__name__)
from ..base import BaseModel, load_local_first, models_dir

# Whisper 幻觉黑名单:large-v3 训练数据吃了大量带版权/水印/频道署名/引流的字幕,在**音乐/器乐/无语音**
# 的模糊音频上会吐这些"记忆里的署名短语"(如 "© BF-WATCH TV 2021"、"请不吝点赞订阅转发打赏…"),且
# 模型对记忆短语很自信、logprob 不低 → 逃过 logprob 滤。这些短语当整段内容出现即为幻觉,正则强标记误伤极低。
_PHANTOM_RE = re.compile(
    r"©|\bAmara\.org|BF-WATCH|\bTV\s*20\d{2}\b|字幕(由|组|制作|志愿)|明镜|点点栏目|请不吝|"
    r"[Tt]hank\s*you\s+for\s+watching|"                       # 强标记(单独出现即幻觉)
    r"(?:点赞|订阅|转发|打赏|关注)(?:[、,，\s]*(?:点赞|订阅|转发|打赏|关注))+",  # 引流词 2+ 连用(整段署名式)
    re.I)
_PHANTOM_COMPRESSION = 3.0     # segment compression_ratio > 此 = 退化重复(循环幻觉),丢弃

# **出口覆盖护栏(漏转补转)**:openai-whisper 在一个 30s 窗口里一旦吐出结束符,窗口余下部分整段跳过、
# 不报错(实录 job ec0732a0 一个 23s clip 只转首句,后 20.5s 有声无词;把尾段单独喂即全出)。故转完
# 自检:有声却无词覆盖 ≥_MISS_MIN 秒的区间 → 官方 ``clip_timestamps`` 只重转这些区间,最多 _COVER_ROUNDS 轮。
# 有声 = 全长 − engines ``pause_detect`` 音节路的停顿(短于一个音节的音节间无声算在说话里;全项目唯一静音判定)。
_MISS_MIN = 2.0                # 连续有声无词 ≥ 此秒 = 漏转(与 S03 漏转告警同口径)
_COVER_ROUNDS = 3              # 补转轮数上限(补不出新词即停;有上限不会无限重试)
_WORD_PAD = 0.3                # 词覆盖外扩(秒):词级戳边界误差 + 词间自然停顿不算漏转


class WhisperEngine(BaseModel):
    """openai-whisper 全文件单次推理 ASR 引擎。
    
    接口地址：engines.WhisperEngine
    
    输入（data 为 JSON 对象）：
      init：构造参数对象，可省略。
      kwargs：推理参数对象，按下方参数填写。
      args：位置参数数组，可省略；与 kwargs 对应同一套推理参数，不重复填写。
    
    构造参数（data.init）：
      device_id：Optional[int]；可省略，默认 None。
    
    推理参数（data.kwargs）：
      input_data：Union[str, Path]；必填。
      language：Optional[str]；可省略，默认 None。
      key_phrases：Optional[list[str]]；可省略，默认 None。
      detect_only：bool；可省略，默认 False。
    
    参数与结果说明：
    全文件单次 ASR 推理，含 tempo 拉伸与时间戳还原。
    
    key_phrases=元数据抽出的主体专名(见 asr_context),给则作 initial_prompt 偏置
    识别器拼对生造/冷门专名(Whisper 原生上下文偏置手段)。
    detect_only=True:只判语种不转写(官方 README 低层用法:前 30s → log-Mel → ``model.detect_language``)。
    
    Returns:
        {"text": str, "segments": list[dict]};detect_only 时
        {"language": str, "language_probs": dict[str, float](前 10 名)}
    
    返回值：
      dict
      普通值直接返回；图像、数组和张量返回引擎域文件引用，可传给后续引擎还原。
    
    执行约定：
      本域内串行完成加载、推理和资源释放；失败返回 execution_failed。
      call_id 可选，用于业务调用去重与取消；不传时采用内核 message_id。
      job_id、attempt、step 为可选审计字段。模型依赖与权重在实际调用时检查。
    """

    ENV = 'hf4-media'
    HEAVY_INFERENCE = True   # 载权重上 GPU:仅管线上下文可用(base 闸 + 纪律测试对拍)
    VRAM_GB = 4.0            # large-v3 fp16 权重 ~3.1G + 激活;< 单卡容量 → 批量可按卡各一份

    # 注:word_timestamps 用 forward hook 捕获 QK 做对齐(whisper/timing.py),**同进程多线程
    # 并发会串台**('NoneType' object is not subscriptable)。故不可线程并发——map_concurrent
    # 已改**纯进程级**(每卡独立进程,天然隔离),此坑不再触发,无需特殊标记。

    # large-v3(非 turbo):turbo 为速度牺牲鲁棒性,易把难段(口音/语速/背景音)判为 no_speech
    # 跳过、或吐幻觉——实录一条 15min 视频丢了 653-684s 一整段(job f44f8326)。full 版更稳,
    # ASR 在整条管线里占比极小(~1/60),慢一两倍可接受。
    _MODEL_NAME = "large-v3"

    def __init__(self, device_id: Optional[int] = None) -> None:
        super().__init__()
        self.model_name = self._MODEL_NAME
        if device_id is not None:
            self.device = f"cuda:{device_id}" if device_id >= 0 else "cpu"

    def _get_inference_context(self):  # type: ignore[override]
        """把推理钉在模型所在卡:openai-whisper 用 Triton kernel,按 current_device 发核,
        模型在 cuda:1 而当前卡是 cuda:0(默认)时 → Triton "cpu tensor" 错。
        原 bare "cuda"(恒 cuda:0)恰好躲过;honor 自动选卡后须显式钉卡。"""
        from contextlib import nullcontext
        if self.device and "cuda" in str(self.device):
            import torch
            return torch.cuda.device(self.device)
        return nullcontext()

    # ── 加载 ──────────────────────────────────────────────────────────────────

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        import whisper

        # 带设备索引(cuda:0/cuda:1/cpu),真正 honor 自动选卡——原为 bare "cuda",
        # whisper 会恒落 current device(cuda:0),无视 _get_best_device 选到的卡。
        local_device = str(device_id if device_id is not None else self.device)

        download_root = str((models_dir() / "hf_cache").resolve())
        # 本地优先(统一入口):本地文件 SHA256 校验通过即纯本地载;缺/坏才兜底联网重下
        self.model = load_local_first(
            lambda: whisper.load_model(self._MODEL_NAME, device=local_device,
                                       download_root=download_root),
            desc=f"whisper {self._MODEL_NAME}")
        self._model_source     = self._MODEL_NAME
        self._model_cache_path = download_root

    # ── 推理 ──────────────────────────────────────────────────────────────────

    def _infer_impl(
        self,
        input_data: Union[str, Path],
        language:   Optional[str] = None,
        key_phrases: Optional[list[str]] = None,
        detect_only: bool = False,
    ) -> dict:
        """全文件单次 ASR 推理，含 tempo 拉伸与时间戳还原。

        key_phrases=元数据抽出的主体专名(见 asr_context),给则作 initial_prompt 偏置
        识别器拼对生造/冷门专名(Whisper 原生上下文偏置手段)。
        detect_only=True:只判语种不转写(官方 README 低层用法:前 30s → log-Mel → ``model.detect_language``)。

        Returns:
            {"text": str, "segments": list[dict]};detect_only 时
            {"language": str, "language_probs": dict[str, float](前 10 名)}
        """
        import whisper

        local_path = Path(input_data)
        if not local_path.exists():
            raise FileNotFoundError(f"音频文件不存在: {local_path}")

        audio = whisper.load_audio(str(local_path))          # float32, 16kHz

        if detect_only:
            mel = whisper.log_mel_spectrogram(whisper.pad_or_trim(audio),
                                              n_mels=self.model.dims.n_mels).to(self.model.device)
            _, probs = self.model.detect_language(mel)
            top = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[:10]
            return {"language": top[0][0], "language_probs": {k: float(v) for k, v in top}}

        # 专名偏置:key_phrases 作 initial_prompt,让解码偏向这些拼写(仅注入词表,
        # 不产出为转录内容;Whisper prompt 上限约 224 token,拼成简短串即可)。
        initial_prompt = None
        if key_phrases:
            initial_prompt = "Terms: " + ", ".join(key_phrases)

        # 语种合法性兜底:上游 LangId(AmberNet)在唱段/音乐/短噪上会吐 Whisper 不认的码(如 'gv' 马恩语),
        # 直接灌进去 get_tokenizer 会 ValueError 崩整批。不在支持集内 → 退回**自动检测**(language=None),
        # 而非放弃整批(显式降级、不静默兜底成错误结果)。
        lang = (language or "").strip().lower() or None
        if lang is not None:
            from whisper.tokenizer import LANGUAGES, TO_LANGUAGE_CODE
            if lang not in LANGUAGES and lang not in TO_LANGUAGE_CODE:
                logger.warning("WhisperEngine 语种码 %r 不被支持 → 退回自动检测", language, extra={'layer': "ENGINES"})
                lang = None

        def _run(prompt: Optional[str], clips: Union[str, list[float]] = "0") -> dict:
            # 抗幻觉/防漏转:condition_on_previous_text=False 切断"前段坏文本→后段跟着崩"的幻觉传播;
            # temperature 元组=失败回退(compression/logprob 超阈自动升温重试)。
            # clips=官方 clip_timestamps(默认 "0"=整条);补转时只转指定区间,时间戳仍在原轴上。
            return self.model.transcribe(
                audio, language=lang, word_timestamps=True, verbose=False,
                initial_prompt=prompt, condition_on_previous_text=False,
                temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0), clip_timestamps=clips)

        # **出口幻觉护栏(诊断→重试→过滤)**:①诊断——任一 segment 命中幻觉黑名单/退化重复;②重试——
        # 若诊断出幻觉且本次带了 initial_prompt(专名 prompt 会诱发署名幻觉),去掉 prompt 重跑一次;
        # ③过滤——最终仍是幻觉的 segment 直接丢(该区无文本 → 下游原声直通,不凭空造字幕)。
        result = _run(initial_prompt)
        prompt = initial_prompt
        if initial_prompt and any(self._is_hallucinated(s) for s in result.get("segments", [])):
            logger.warning("WhisperEngine 检出幻觉段 → 去 prompt 重试", extra={'layer': "ENGINES"})
            prompt = None
            result = _run(None)
        raw_segs = list(result.get("segments", []))

        # **出口覆盖护栏**(见 _MISS_MIN 注):有声无词 ≥_MISS_MIN 的区间只重转这些区间,补回的段并入。
        voiced = self._voiced_spans(audio)
        for rnd in range(1, _COVER_ROUNDS + 1):
            miss = self._missed_spans(raw_segs, voiced)
            if not miss:
                break
            logger.warning("WhisperEngine 漏转自检 第%d轮:有声无词 %s → 重转", rnd, [(round(a, 2), round(b, 2)) for a, b in miss], extra={'layer': "ENGINES"})
            got = [s for s in _run(prompt, [t for ab in miss for t in ab]).get("segments", [])
                   if str(s.get("text", "")).strip()]
            if not got:
                break
            raw_segs = sorted(raw_segs + got, key=lambda s: float(s["start"]))
        else:
            miss = self._missed_spans(raw_segs, voiced)
        if miss:   # 显式留痕:补转后仍有声无词(可能是非语音人声/笑声/器乐残留),交下游判断
            logger.warning("WhisperEngine 补转后仍有声无词 %s", [(round(a, 2), round(b, 2)) for a, b in miss], extra={'layer': "ENGINES"})

        n_drop = 0
        segments: list[dict] = []
        for seg in raw_segs:
            if self._is_hallucinated(seg):               # 过滤:幻觉署名/退化重复段丢弃
                n_drop += 1
                continue
            words = [
                {
                    "word":  w.get("word", ""),
                    "start": round(float(w.get("start", 0)), 3),
                    "end":   round(float(w.get("end",   0)), 3),
                }
                for w in (seg.get("words") or [])
            ]
            segments.append({
                "start": round(float(seg["start"]), 3),
                "end":   round(float(seg["end"]),   3),
                "text":  seg["text"].strip(),
                "words": words,
                # 置信度指标（供下游判定识别可信度，如次片段糊音过滤）
                "avg_logprob":       float(seg.get("avg_logprob", 0.0)),
                "no_speech_prob":    float(seg.get("no_speech_prob", 0.0)),
                "compression_ratio": float(seg.get("compression_ratio", 0.0)),
            })

        if n_drop:
            logger.warning("WhisperEngine 过滤幻觉段 %d(版权署名/退化重复)", n_drop, extra={'layer': "ENGINES"})
        return {
            "text":     " ".join(s["text"] for s in segments).strip(),
            "segments": segments,
        }

    @staticmethod
    def _voiced_spans(audio) -> list[tuple[float, float]]:
        """有声区间(秒)= 全长 − engines ``pause_detect`` 音节路的停顿(整段无声 → 空)。护栏问的是"有没有一段在说话却没词",
        音节间短于一个音节的无声属于说话本身;若扣全部无声核心,一句 2.5s 的话只剩 1.1s"有声"(10-06 实测)。"""
        from whisper.audio import SAMPLE_RATE
        from .pause_detect import detect_pauses

        dur = len(audio) / SAMPLE_RATE
        spans: list[tuple[float, float]] = []
        cur = 0.0
        for a, b in detect_pauses(audio, SAMPLE_RATE).syllable:
            if a > cur:
                spans.append((cur, a))
            cur = max(cur, b)
        if cur < dur:
            spans.append((cur, dur))
        return spans

    @staticmethod
    def _missed_spans(segs: list[dict], voiced: list[tuple[float, float]]) -> list[tuple[float, float]]:
        """有声却无词覆盖的区间:各无词空档(词区外扩 _WORD_PAD)内的有声部分,首末有声帧收边,
        空档内有声总量 ≥_MISS_MIN 才算漏转。空文本段不算覆盖。"""
        cover = sorted((float(w["start"]) - _WORD_PAD, float(w["end"]) + _WORD_PAD)
                       for s in segs if str(s.get("text", "")).strip()
                       for w in (s.get("words") or [{"start": s["start"], "end": s["end"]}]))
        end = voiced[-1][1] if voiced else 0.0
        gaps: list[tuple[float, float]] = []
        cur = 0.0
        for a, b in cover:
            if a > cur:
                gaps.append((cur, a))
            cur = max(cur, b)
        if cur < end:
            gaps.append((cur, end))
        out: list[tuple[float, float]] = []
        for ga, gb in gaps:
            parts = [(max(a, ga), min(b, gb)) for a, b in voiced if min(b, gb) > max(a, ga)]
            if parts and sum(b - a for a, b in parts) >= _MISS_MIN:
                out.append((parts[0][0], parts[-1][1]))
        return out

    @staticmethod
    def _is_hallucinated(seg: dict) -> bool:
        """诊断一个 segment 是否 Whisper 幻觉:命中版权/署名/引流黑名单,或退化重复(compression_ratio 过高)。"""
        t = str(seg.get("text", "")).strip()
        if not t:
            return False
        if _PHANTOM_RE.search(t):
            return True
        return float(seg.get("compression_ratio", 0.0)) > _PHANTOM_COMPRESSION

    # ── 资源释放 ──────────────────────────────────────────────────────────────

