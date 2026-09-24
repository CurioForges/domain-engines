"""WhisperEngine: openai-whisper 全文件单次推理 ASR 引擎。
(自 src/engines/whisper_engine.py 移植,业务逻辑零改动,仅换 logger/base import。)

  - 使用 openai-whisper 官方库
  - 整条人声音轨一次性送入，无分段切割
  - 分段策略与 openai-whisper 一致（按标点切分，保留大小写和标点）
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional, Union

from atelier_core.core import logger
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


class WhisperEngine(BaseModel):
    """openai-whisper 全文件单次推理 ASR 引擎。"""
    HEAVY_INFERENCE = True   # 载权重上 GPU:仅管线上下文可用(base 闸 + 纪律测试对拍)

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
                logger.warning("WhisperEngine 语种码 %r 不被支持 → 退回自动检测", language, layer="ENGINES")
                lang = None

        def _run(prompt: Optional[str]) -> dict:
            # 抗幻觉/防漏转:condition_on_previous_text=False 切断"前段坏文本→后段跟着崩"的幻觉传播;
            # temperature 元组=失败回退(compression/logprob 超阈自动升温重试)。
            return self.model.transcribe(
                audio, language=lang, word_timestamps=True, verbose=False,
                initial_prompt=prompt, condition_on_previous_text=False,
                temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0))

        # **出口幻觉护栏(诊断→重试→过滤)**:①诊断——任一 segment 命中幻觉黑名单/退化重复;②重试——
        # 若诊断出幻觉且本次带了 initial_prompt(专名 prompt 会诱发署名幻觉),去掉 prompt 重跑一次;
        # ③过滤——最终仍是幻觉的 segment 直接丢(该区无文本 → 下游原声直通,不凭空造字幕)。
        result = _run(initial_prompt)
        if initial_prompt and any(self._is_hallucinated(s) for s in result.get("segments", [])):
            logger.warning("WhisperEngine 检出幻觉段 → 去 prompt 重试", layer="ENGINES")
            result = _run(None)
        n_drop = 0

        segments: list[dict] = []
        for seg in result.get("segments", []):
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
            logger.warning("WhisperEngine 过滤幻觉段 %d(版权署名/退化重复)", n_drop, layer="ENGINES")
        return {
            "text":     " ".join(s["text"] for s in segments).strip(),
            "segments": segments,
        }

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

