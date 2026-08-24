"""WhisperEngine: openai-whisper 全文件单次推理 ASR 引擎。
(自 src/engines/whisper_engine.py 移植,业务逻辑零改动,仅换 logger/base import。)

  - 使用 openai-whisper 官方库
  - 整条人声音轨一次性送入，无分段切割
  - 分段策略与 openai-whisper 一致（按标点切分，保留大小写和标点）
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

from ... import logger
from ..base import BaseModel, models_dir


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
        self.model = whisper.load_model(
            self._MODEL_NAME,
            device=local_device,
            download_root=download_root,
        )
        self._model_source     = self._MODEL_NAME
        self._model_cache_path = download_root

    # ── 推理 ──────────────────────────────────────────────────────────────────

    def _infer_impl(
        self,
        input_data: Union[str, Path],
        language:   Optional[str] = None,
        key_phrases: Optional[list[str]] = None,
    ) -> dict:
        """全文件单次 ASR 推理，含 tempo 拉伸与时间戳还原。

        key_phrases=元数据抽出的主体专名(见 asr_context),给则作 initial_prompt 偏置
        识别器拼对生造/冷门专名(Whisper 原生上下文偏置手段)。

        Returns:
            {"text": str, "segments": list[dict]}
        """
        import whisper

        local_path = Path(input_data)
        if not local_path.exists():
            raise FileNotFoundError(f"音频文件不存在: {local_path}")

        audio = whisper.load_audio(str(local_path))          # float32, 16kHz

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

        result = self.model.transcribe(
            audio,
            language=lang,
            word_timestamps=True,
            verbose=False,
            initial_prompt=initial_prompt,
            # 抗幻觉/防漏转:condition_on_previous_text=False 切断"前段坏文本→后段跟着崩"的
            # 幻觉传播(实录 681-684s 吐 'theалистoc IC2D' 乱码);temperature 元组=失败回退
            # (compression/logprob 超阈自动升温重试,而非直接放弃整段)。
            condition_on_previous_text=False,
            temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
        )

        segments: list[dict] = []
        for seg in result.get("segments", []):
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

        # logger.info(
        #     "ASR 完成 lang=%s segments=%d",
        #     result.get("language", "?"), len(segments),
        #     layer="ENGINES", component="WhisperEngine",
        # )
        return {
            "text":     (result.get("text") or "").strip(),
            "segments": segments,
        }

    # ── 资源释放 ──────────────────────────────────────────────────────────────

