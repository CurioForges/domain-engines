from __future__ import annotations

import contextlib
import logging
import re
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Optional

import soundfile as sf
import torch
import torchaudio

from src.common import logger
from .base import BaseModel




class IndexTTSEngine(BaseModel):
    """IndexTTS 2.0 声纹克隆引擎 - 中文语音合成（Bilibili）。

    代码源：src/engines/indextts/（git 子模块，indextts.infer_v2.IndexTTS2）
    支持双参考音频：spk_audio_prompt（声纹）+ emo_audio_prompt（语气）

    下载模型权重：
        huggingface-cli download IndexTeam/IndexTTS \\
            --local-dir checkpoints/indextts/checkpoints

    模型目录由 config.toml [models].models_dir + _MODEL_DIR 决定。
    """

    _MODEL_NAME = "IndexTTS"

    # 子模块根目录（包含 indextts/ Python 包）
    _REPO_DIR = Path(__file__).parent / "indextts"

    # 相对于 get_models_dir() 的模型权重目录
    _MODEL_DIR = "indextts/checkpoints"

    _INFERENCE_PARAMS = {
        "top_p": 0.8,
        "top_k": 30,
        "temperature": 0.8,       # 降低随机性，减少 attention 回头复读
        "repetition_penalty": 10.0,
        "num_beams": 3,
        "max_mel_tokens": 2000,   # 默认 600 (~6–8s)，长句触顶后模型易复读；扩至 ~20s
    }

    # tn.processor 给每个 Normalizer 创建的 logger 名称，推理时产生大量 INFO 噪声
    _WETEXT_LOGGER_NAMES = ("wetext-zh_normalizer", "wetext-en_normalizer")

    _ACRONYM_RE = re.compile(r"\b([A-Z]{2,})\b")
    _WETEXT_LOCK: threading.Lock = threading.Lock()

    @staticmethod
    def _expand_acronyms(text: str) -> str:
        """将独立全大写缩写拆成逐字母形式，例如 CIG → C I G。"""
        return IndexTTSEngine._ACRONYM_RE.sub(
            lambda m: " ".join(m.group(1)), text
        )

    @staticmethod
    @contextlib.contextmanager
    def _quiet_wetext_loggers():
        """临时静默 WETEXT 规范化日志，避免污染任务输出。

        tn/processor.py 的 build_fst() 在每次调用时会执行：
          logger.setLevel(logging.INFO)   ← 覆盖我们的 ERROR 设置
          logger.addHandler(StreamHandler(...))  ← 每次追加新 handler
        仅靠 setLevel 不够，需要挂 Filter 拦截所有记录。

        线程安全：多实例并发时每个实例各持独立 _block filter 对象，
        _WETEXT_LOCK 仅在 addFilter/removeFilter 的极短操作上持锁，
        不在 yield（推理期间）持锁，两路推理可真正并行。
        """

        class _Block(logging.Filter):
            def filter(self, record: logging.LogRecord) -> bool:
                return False

        _block = _Block()
        with IndexTTSEngine._WETEXT_LOCK:
            for name in IndexTTSEngine._WETEXT_LOGGER_NAMES:
                lg = logging.getLogger(name)
                lg.setLevel(logging.ERROR)
                lg.propagate = False
                lg.addFilter(_block)
        try:
            yield
        finally:
            with IndexTTSEngine._WETEXT_LOCK:
                for name in IndexTTSEngine._WETEXT_LOGGER_NAMES:
                    logging.getLogger(name).removeFilter(_block)

    def __init__(self, device_id: Optional[int] = None) -> None:
        super().__init__()
        self.model_name = self._MODEL_NAME
        if device_id is not None:
            self.device = f"cuda:{device_id}" if device_id >= 0 else "cpu"

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        import os
        import sys
        from src.common.config import get_models_dir

        repo_root = str(self._REPO_DIR.absolute())
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)

        if not self._REPO_DIR.exists() or not (self._REPO_DIR / "indextts").exists():
            raise RuntimeError(
                "IndexTTS 子模块未初始化，请执行：\n"
                "  git submodule update --init src/engines/indextts"
            )

        model_dir = get_models_dir() / self._MODEL_DIR
        cfg_path = model_dir / "config.yaml"
        if not cfg_path.exists():
            raise FileNotFoundError(
                f"IndexTTS 模型未找到: {model_dir}\n"
                f"请下载模型权重：\n"
                f"  huggingface-cli download IndexTeam/IndexTTS "
                f"--local-dir {model_dir}"
            )

        # infer_v2 在模块级设置了相对路径的 HF_HUB_CACHE，需要覆盖为绝对路径。
        hf_cache = get_models_dir() / "hf_cache"
        hf_cache.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HUB_CACHE"] = str(hf_cache)

        from indextts.infer_v2 import IndexTTS2  # type: ignore # noqa: PLC0415

        with self._quiet_wetext_loggers():
            self.model = IndexTTS2(
                cfg_path=str(cfg_path),
                model_dir=str(model_dir),
                use_fp16=False,
                device=self.device,
            )

        self._model_source = str(cfg_path)
        self._model_cache_path = str(model_dir.resolve())


    def _trim_trailing_silence(self, path: Path, top_db: float = 35.0) -> None:
        """Trim trailing silence from audio file in-place."""
        audio, sr = torchaudio.load(str(path))
        frame_len = max(1, int(sr * 0.01))  # 10ms frames
        n_frames = audio.shape[1] // frame_len
        if n_frames == 0:
            return

        frames = audio[:, :n_frames * frame_len].reshape(audio.shape[0], n_frames, frame_len)
        rms = frames.float().pow(2).mean(dim=-1).sqrt().max(dim=0).values  # [n_frames]

        ref = rms.max().item()
        if ref == 0:
            return

        threshold = ref * (10 ** (-top_db / 20))
        nonsilent = (rms > threshold).nonzero(as_tuple=False)
        if len(nonsilent) == 0:
            return

        last_frame = nonsilent[-1].item()
        keep = min((last_frame + 5) * frame_len, audio.shape[1])  # 50ms buffer
        if keep >= audio.shape[1]:
            return

        torchaudio.save(str(path), audio[:, :keep], sr)

    def _infer_impl(
        self,
        text: str,
        reference_audio: Path,
        output_dir: Path | None = None,
        emotion_audio: Path | None = None,
        emo_alpha: float = 1.0,
        **_kwargs,
    ) -> dict:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Text input cannot be empty")
        text = self._expand_acronyms(text)

        ref_path = Path(reference_audio)
        if not ref_path.exists():
            raise FileNotFoundError(f"Reference audio not found: {ref_path}")

        output_path = Path(output_dir) if output_dir else Path("./output_tts.wav")
        if output_path.is_dir() or not output_path.suffix:
            output_path = output_path / "output_tts.wav"
        output_path.parent.mkdir(parents=True, exist_ok=True)

        emo_path = None
        if emotion_audio:
            emo_p = Path(emotion_audio)
            if emo_p.exists():
                try:
                    info = sf.info(str(emo_p))
                    if info.duration >= 0.3:
                        emo_path = str(emo_p)
                except Exception:
                    pass

        _MIN_DUR  = 0.15  # 低于此值视为静音/空输出，触发重试
        _MAX_RETRY = 3    # 第3次尝试用于兜底复读重试
        # 重试策略：先去掉情绪参考（保留声纹，避免 emo 条件触发循环），
        # 仍复读时再降 temperature，尽量晚引入语气损失。
        # attempt 0: 正常（含 emo），attempt 1: 去 emo，attempt 2: 去 emo + 降温
        _retry_emo   = [emo_path, None,     None]
        _retry_alpha = [emo_alpha, 1.0,     1.0]
        _retry_temp  = [self._INFERENCE_PARAMS["temperature"],
                        self._INFERENCE_PARAMS["temperature"], 0.5]
        last_exc: Exception | None = None
        for _attempt in range(_MAX_RETRY):
            _params = {**self._INFERENCE_PARAMS, "temperature": _retry_temp[_attempt]}
            _cur_emo   = _retry_emo[_attempt]
            _cur_alpha = _retry_alpha[_attempt]
            try:
                with self._quiet_wetext_loggers():
                    self.model.infer(
                        spk_audio_prompt=str(ref_path),
                        text=text,
                        output_path=str(output_path),
                        emo_audio_prompt=_cur_emo,
                        emo_alpha=_cur_alpha,
                        **_params,
                    )
                self._trim_trailing_silence(output_path)
                audio_data, sr = sf.read(str(output_path))
                duration = len(audio_data) / sr
                if duration < _MIN_DUR:
                    logger.warning(
                        "IndexTTS 产出过短 attempt=%s dur=%.3fs text=%r，重试",
                        _attempt + 1, duration, text[:40], layer="ENGINE", component="IndexTTSEngine",
                    )
                    continue
                if _attempt < _MAX_RETRY - 1 and self._detect_repetition(
                    output_path, duration, text, self.device
                ):
                    logger.warning(
                        "IndexTTS 检测到复读 attempt=%s dur=%.2fs emo=%s temp=%.1f text=%r，重试",
                        _attempt + 1, duration,
                        "yes" if _cur_emo else "no", _retry_temp[_attempt], text[:40],
                        layer="ENGINE", component="IndexTTSEngine",
                    )
                    continue
                return {"path": str(output_path), "duration": duration}
            except Exception as exc:
                last_exc = exc
                logger.warning(
                    "IndexTTS 推理异常 attempt=%s err=%s，重试",
                    _attempt + 1, exc, layer="ENGINE", component="IndexTTSEngine",
                )

        raise RuntimeError(
            f"IndexTTS 推理失败（{_MAX_RETRY} 次均未产出有效音频）"
            + (f"：{last_exc}" if last_exc else "：音频过短")
        )

    # ── 复读检测：faster-whisper tiny，按 device 缓存（与 TTS 同卡）──────────
    _asr_models: ClassVar[dict[str, Any]] = {}
    _asr_model_lock: ClassVar[threading.Lock] = threading.Lock()
    # faster-whisper 同一实例不支持并发推理，每 device 一把推理锁串行化转录调用
    _asr_infer_locks: ClassVar[dict[str, threading.Lock]] = {}

    @classmethod
    def _get_asr_model(cls, device: str = "cpu") -> Any:
        """懒加载 faster-whisper tiny，与传入 device 绑定，进程内按卡复用。"""
        if device not in cls._asr_models:
            with cls._asr_model_lock:
                if device not in cls._asr_models:
                    from faster_whisper import WhisperModel
                    compute_type = "float16" if device.startswith("cuda") else "int8"
                    logger.info(
                        "加载 TTS 复读检测模型 (faster-whisper tiny / %s %s)",
                        device, compute_type, layer="ENGINE", component="IndexTTSEngine",
                    )
                    cls._asr_models[device] = WhisperModel(
                        "tiny", device=device, compute_type=compute_type,
                    )
                    cls._asr_infer_locks[device] = threading.Lock()
        return cls._asr_models[device]

    @classmethod
    def _detect_repetition(cls, path: Path, duration: float, text: str = "",
                           device: str = "cpu", min_dur: float = 3.0) -> bool:
        """用快速 ASR 转录检测 TTS 是否有复读。

        转录后检查：(1) 字符数明显超出原文长度；(2) 6-gram 重复。
        首次调用会加载模型（约 13s），后续 ~0.5s/段。
        """
        if duration < min_dur:
            return False
        try:
            model = cls._get_asr_model(device)
            infer_lock = cls._asr_infer_locks.get(device) or cls._asr_model_lock
            with infer_lock:
                segs, _ = model.transcribe(str(path), language="zh", beam_size=1)
                transcription = "".join(s.text for s in segs)
            # 去掉标点/空格，只保留字符
            tr_chars = re.sub(r"[^\u4e00-\u9fff0-9a-zA-Z]", "", transcription)
            if not tr_chars:
                return False
            # 检查 1：转录字符数明显超出原文（说明有多余内容）
            src_chars = re.sub(r"[^\u4e00-\u9fff0-9a-zA-Z]", "", text)
            if src_chars and len(tr_chars) > len(src_chars) * 1.3 and len(tr_chars) - len(src_chars) > 8:
                logger.debug(
                    "复读检测: 转录字数 %d > 原文 %d * 1.3，判定复读",
                    len(tr_chars), len(src_chars), layer="ENGINE", component="IndexTTSEngine",
                )
                return True
            # 检查 2：6-gram 重复（相同 6 字连续序列出现超过一次）
            n = 6
            seen: set[str] = set()
            for i in range(len(tr_chars) - n + 1):
                sub = tr_chars[i:i + n]
                if sub in seen:
                    logger.debug(
                        "复读检测: 6-gram %r 重复，判定复读",
                        sub, layer="ENGINE", component="IndexTTSEngine",
                    )
                    return True
                seen.add(sub)
        except Exception as exc:
            logger.debug(
                "复读检测异常，跳过 err=%s", exc, layer="ENGINE", component="IndexTTSEngine",
            )
        return False

    def _release_resources(self) -> None:
        if self.model is not None:
            del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
