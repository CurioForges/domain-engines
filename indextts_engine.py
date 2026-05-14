from __future__ import annotations

import contextlib
import logging
import os
import re
import threading
from pathlib import Path
from typing import Optional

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
        "max_mel_tokens": 1200,   # 默认 600 (~6–8s)，长句触顶后模型易复读；扩至 ~20s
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

    @staticmethod
    def _expected_duration(text: str) -> float:
        """按字符类型估算正常语速下的预期时长（秒）。

        中文语音约 4 字/秒，英文约 14 字符/秒（含空格），
        取两者加权避免中英混排误判。
        额外加 0.3s 作为句末停顿余量。
        """
        cjk = sum(1 for ch in text if "一" <= ch <= "鿿")
        ascii_chars = sum(1 for ch in text if ch.isascii() and not ch.isspace())
        return cjk / 4.0 + ascii_chars / 14.0 + 0.3

    def _correct_speech_rate(self, path: Path, text: str) -> None:
        """若合成语速过慢，用 ffmpeg atempo 将音频压缩到正常语速。

        触发条件：实际时长 > 预期时长 × 1.6。
        atempo 上限 2.0（ffmpeg 单级限制），超过时链式两级滤镜。
        """
        import subprocess
        import shutil

        audio_data, sr = sf.read(str(path))
        actual = len(audio_data) / sr
        expected = self._expected_duration(text)
        ratio = actual / expected if expected > 0 else 1.0

        if ratio <= 1.6:
            return

        # 钳位到合理范围：最多加速 3 倍，避免极端情况
        ratio = min(ratio, 3.0)
        logger.info(
            "TTS 语速过慢（%.1fx），atempo 修正：%.2f",
            ratio, ratio, layer="ENGINE",
        )

        # ffmpeg atempo 单次只支持 [0.5, 2.0]，超过 2 倍需链式
        if ratio <= 2.0:
            atempo_filter = f"atempo={ratio:.4f}"
        else:
            # 两级：ratio = a * b，令 a = sqrt(ratio)，b = ratio/a
            a = ratio ** 0.5
            b = ratio / a
            atempo_filter = f"atempo={a:.4f},atempo={b:.4f}"

        tmp = path.with_suffix(".atempo.wav")
        cmd = [
            "ffmpeg", "-y", "-i", str(path),
            "-filter:a", atempo_filter,
            "-ar", str(sr),
            str(tmp),
        ]
        result = subprocess.run(cmd, capture_output=True)
        if result.returncode != 0:
            logger.warning("atempo 修正失败，保留原始音频", layer="ENGINE")
            tmp.unlink(missing_ok=True)
            return

        shutil.move(str(tmp), str(path))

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

        with open(os.devnull, "w") as _devnull, \
             contextlib.redirect_stdout(_devnull), \
             contextlib.redirect_stderr(_devnull), \
             self._quiet_wetext_loggers():
            self.model.infer(
                spk_audio_prompt=str(ref_path),
                text=text,
                output_path=str(output_path),
                emo_audio_prompt=emo_path,
                emo_alpha=emo_alpha if emo_path else 1.0,
                **self._INFERENCE_PARAMS,
            )

        self._trim_trailing_silence(output_path)
        self._correct_speech_rate(output_path, text)

        audio_data, sr = sf.read(str(output_path))
        duration = len(audio_data) / sr

        return {"path": str(output_path), "duration": duration}

    def _release_resources(self) -> None:
        if self.model is not None:
            del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
