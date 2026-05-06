from __future__ import annotations

import contextlib
import io
from pathlib import Path
from typing import Optional

import soundfile as sf
import torch
import torchaudio

from .base import BaseModel


class CosyVoice2Engine(BaseModel):
    """CosyVoice 声纹克隆引擎 - 中文语音合成（阿里 FunAudioLLM）。

    代码源：src/engines/cosyvoice/（git 子模块，AutoModel 自动识别版本）
    推荐模型：Fun-CosyVoice3-0.5B-2512（最优质量，WER 0.81）

    下载命令（二选一）：
        # 推荐：CosyVoice 3（更高质量）
        huggingface-cli download FunAudioLLM/Fun-CosyVoice3-0.5B-2512 \\
            --local-dir checkpoints/cosyvoice3-0.5b

        # 备选：CosyVoice 2
        huggingface-cli download FunAudioLLM/CosyVoice2-0.5B \\
            --local-dir checkpoints/cosyvoice2-0.5b

    模型位由 config.toml [models].models_dir + _MODEL_DIR 决定。
    """

    _MODEL_NAME = "CosyVoice2"

    # 子模块根目录（包含 cosyvoice/ Python 包 与 third_party/Matcha-TTS）
    _REPO_DIR = Path(__file__).parent / "cosyvoice"

    # 相对于 get_models_dir() 的模型目录名；改为 cosyvoice2-0.5b 可降级到 CosyVoice2
    _MODEL_DIR = "cosyvoice3-0.5b"

    _INFERENCE_PARAMS = {
        # 语速倍率：1.0 = 正常，1.1 = 略快，适合配音（避免 TTS 拖慢整体节奏）
        "speed": 1.0,
    }


    def __init__(self, device_id: Optional[int] = None) -> None:
        super().__init__()
        self.model_name = self._MODEL_NAME
        if device_id is not None:
            self.device = f"cuda:{device_id}" if device_id >= 0 else "cpu"

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        import sys
        from src.common.config import get_models_dir

        repo_root = str(self._REPO_DIR.absolute())
        matcha_root = str((self._REPO_DIR / "third_party" / "Matcha-TTS").absolute())
        for p in (repo_root, matcha_root):
            if p not in sys.path:
                sys.path.insert(0, p)

        if not self._REPO_DIR.exists() or not (self._REPO_DIR / "cosyvoice").exists():
            raise RuntimeError(
                "CosyVoice2 子模块未初始化，请执行：\n"
                "  git submodule update --init src/engines/cosyvoice"
            )

        # Pre-stub modules that have training-only imports we don't need at inference time.
        # hyperpyyaml resolves every !name: and !new: entry in cosyvoice3.yaml by importing
        # its module — even for dataset processors that are never called during inference.
        # Stubs bypass those heavy imports while keeping the yaml loadable.
        import importlib
        import types

        # matcha.utils: __init__.py pulls in gdown/wget/matplotlib (training deps).
        # Stub with __path__ so submodule imports (matcha.utils.pylogger, matcha.utils.audio)
        # still work; set as attribute on matcha so pydoc.locate can traverse it.
        if "matcha.utils" not in sys.modules:
            matcha_pkg = importlib.import_module("matcha")
            _matcha_utils = types.ModuleType("matcha.utils")
            _matcha_utils.__path__ = [str(self._REPO_DIR / "third_party" / "Matcha-TTS" / "matcha" / "utils")]
            _matcha_utils.__package__ = "matcha.utils"
            sys.modules["matcha.utils"] = _matcha_utils
            matcha_pkg.utils = _matcha_utils # type: ignore

        # cosyvoice.dataset.processor: imports pyarrow/whisper (not needed for inference).
        # Stub with placeholder attributes for all training functions referenced in the yaml.
        # Also register it as an attribute on cosyvoice.dataset so pydoc.locate can traverse:
        #   cosyvoice → cosyvoice.dataset → cosyvoice.dataset.processor → parquet_opener
        if "cosyvoice.dataset.processor" not in sys.modules:
            _noop = lambda *a, **k: None  # noqa: E731
            _proc_stub = types.ModuleType("cosyvoice.dataset.processor")
            for _fn in ("parquet_opener", "tokenize", "filter", "resample", "truncate",
                        "compute_fbank", "compute_f0", "parse_embedding", "shuffle",
                        "sort", "batch", "padding"):
                setattr(_proc_stub, _fn, _noop)
            sys.modules["cosyvoice.dataset.processor"] = _proc_stub
            _dataset_pkg = importlib.import_module("cosyvoice.dataset")
            _dataset_pkg.processor = _proc_stub # type: ignore

        from cosyvoice.cli.cosyvoice import AutoModel  # type: ignore # noqa: PLC0415

        model_dir = get_models_dir() / self._MODEL_DIR
        has_yaml = any((model_dir / f).exists() for f in ("cosyvoice3.yaml", "cosyvoice2.yaml", "cosyvoice.yaml"))
        if not has_yaml:
            raise FileNotFoundError(
                f"CosyVoice 模型未找到: {model_dir}\n"
                f"推荐下载 CosyVoice3（最优质量）：\n"
                f"  huggingface-cli download FunAudioLLM/Fun-CosyVoice3-0.5B-2512 "
                f"--local-dir {model_dir}\n"
                f"或降级到 CosyVoice2（改 _MODEL_DIR = 'cosyvoice2-0.5b' 后）：\n"
                f"  huggingface-cli download FunAudioLLM/CosyVoice2-0.5B "
                f"--local-dir {{get_models_dir()}}/cosyvoice2-0.5b"
            )

        with contextlib.redirect_stdout(io.StringIO()):
            self.model = AutoModel(model_dir=str(model_dir))

        detected_yaml = next(
            (model_dir / f for f in ("cosyvoice3.yaml", "cosyvoice2.yaml", "cosyvoice.yaml") if (model_dir / f).exists()),
            model_dir,
        )
        self._model_source = str(detected_yaml)
        self._model_cache_path = str(model_dir.resolve())

    def _trim_ref(self, src: Path, cache_dir: Path) -> Path:
        """Trim reference audio to 30s if needed (CosyVoice3 hard limit)."""
        audio, sr = torchaudio.load(str(src))
        max_samples = 30 * sr
        if audio.shape[1] <= max_samples:
            return src
        audio = audio[:, :max_samples]
        dst = cache_dir / f"_ref_trim_{src.stem}.wav"
        torchaudio.save(str(dst), audio, sr)
        return dst

    def _infer_impl(
        self,
        text: str,
        reference_audio: Path,
        output_dir: Path | None = None,
        emotion_audio: Path | None = None,
        **_kwargs,
    ) -> dict:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Text input cannot be empty")

        ref_path = Path(reference_audio)
        if not ref_path.exists():
            raise FileNotFoundError(f"Reference audio not found: {ref_path}")

        output_path = Path(output_dir) if output_dir else Path("./output_tts.wav")
        if output_path.is_dir() or not output_path.suffix:
            output_path = output_path / "output_tts.wav"
        output_path.parent.mkdir(parents=True, exist_ok=True)

        ref_path = self._trim_ref(ref_path, output_path.parent)

        frontend = self.model.frontend

        # Pre-normalize text before inference: frontend_instruct2 passes chunk_text
        # directly to _extract_text_token, bypassing text_normalize internally.
        text_chunks = frontend.text_normalize(text, split=True, text_frontend=True)

        # Pre-extract emotion flow conditioning once (if provided).
        # Replace flow_prompt_speech_token + prompt_speech_feat with features from
        # the emotion audio while keeping llm/flow_embedding from the primary
        # reference for stable voice identity. This uses the actual prosody path
        # into the flow model rather than speaker embedding blending (which only
        # carries identity information, not prosody).
        emo_flow_token: torch.Tensor | None = None
        emo_flow_token_len: torch.Tensor | None = None
        emo_speech_feat: torch.Tensor | None = None
        emo_speech_feat_len: torch.Tensor | None = None
        if emotion_audio is not None:
            emo_path = self._trim_ref(Path(emotion_audio), output_path.parent)
            emo_speech_feat, emo_speech_feat_len = frontend._extract_speech_feat(str(emo_path))
            emo_flow_token, emo_flow_token_len = frontend._extract_speech_token(str(emo_path))
            # CosyVoice2/3: enforce speech_feat length = 2 × token length
            if self.model.sample_rate == 24000:
                token_len = min(int(emo_speech_feat.shape[1] / 2), emo_flow_token.shape[1]) # type: ignore
                emo_speech_feat = emo_speech_feat[:, :2 * token_len] # type: ignore
                emo_speech_feat_len = torch.tensor([2 * token_len], dtype=torch.int32).to(emo_speech_feat.device)
                emo_flow_token = emo_flow_token[:, :token_len] # type: ignore
                emo_flow_token_len = torch.tensor([token_len], dtype=torch.int32).to(emo_flow_token.device)

        # CosyVoice3 uses stochastic nucleus sampling; occasionally it generates mostly
        # silent tokens that get filtered, yielding near-empty audio. Retry up to
        # _MAX_RETRIES times and keep the longest result.
        # Minimum: 0.05s per character (20 chars/second absolute floor), at least 0.3s.
        _MAX_RETRIES = 2
        _MIN_DURATION = max(0.3, len(text.strip()) * 0.05)

        best_audio: torch.Tensor | None = None
        for _attempt in range(1 + _MAX_RETRIES):
            chunks: list[torch.Tensor] = []
            with contextlib.redirect_stdout(io.StringIO()):
                for chunk_text in text_chunks:
                    # cross_lingual: removes English speech tokens from LLM path,
                    # keeps flow conditioning (voice identity + timbre) from ref_path.
                    tts_chunk = "<|endofprompt|>" + chunk_text
                    model_input = frontend.frontend_cross_lingual(
                        tts_chunk, str(ref_path), self.model.sample_rate, ""
                    )
                    if emo_flow_token is not None:
                        model_input["flow_prompt_speech_token"] = emo_flow_token
                        model_input["flow_prompt_speech_token_len"] = emo_flow_token_len
                        model_input["prompt_speech_feat"] = emo_speech_feat
                        model_input["prompt_speech_feat_len"] = emo_speech_feat_len
                    for out in self.model.model.tts(
                        **model_input,
                        speed=self._INFERENCE_PARAMS["speed"],
                        stream=False,
                    ):
                        chunks.append(out["tts_speech"])

            if not chunks:
                continue

            candidate = torch.cat(chunks, dim=1)
            if best_audio is None or candidate.shape[1] > best_audio.shape[1]:
                best_audio = candidate

            if best_audio.shape[1] / self.model.sample_rate >= _MIN_DURATION:
                break

        if best_audio is None or best_audio.shape[1] == 0:
            raise RuntimeError("CosyVoice2 synthesis produced no output after retries")

        torchaudio.save(str(output_path), best_audio, self.model.sample_rate)

        audio_data, sr = sf.read(str(output_path))
        duration = len(audio_data) / sr

        return {"path": str(output_path), "duration": duration}

    def _release_resources(self) -> None:
        if self.model is not None:
            del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
