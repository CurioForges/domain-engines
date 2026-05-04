from .base import BaseModel
from typing import Optional
from pathlib import Path
import contextlib
import logging
import os
import torch
import soundfile as sf


class IndexTTS2Engine(BaseModel):
    """IndexTTS2 声纹克隆引擎 - 中文语音合成。

    完全由引擎控制：
    - 模型选择 (IndexTTS2)
    - 推理参数（情感、时长控制等）
    - 设备管理（自动选最优GPU）

    用户只需：文本 + 音色参考 → 获取合成音频
    """

    _MODEL_NAME = "IndexTTS2"
    # indextts Python 代码目录（打包时随 src 一起进 exe）
    _CODE_DIR = Path(__file__).parent / "indextts"

    _INFERENCE_PARAMS = {
        "use_fp16": False,        
        "use_cuda_kernel": False, 
        "emo_alpha": 0.8,         
    }

    # 时长估算公式参数（基于测试数据拟合）
    _DURATION_COEF_CHINESE = 0.1154  # 中文每字系数
    _DURATION_COEF_ENGLISH = 0.03    # 英文每字系数
    _DURATION_BIAS = 0.8582           # 基础偏移
    _WETEXT_LOGGER_NAMES = (
        "WETEXT",
        "wetext-zh_normalizer",
        "wetext-en_normalizer",
    )

    @staticmethod
    @contextlib.contextmanager
    def _quiet_wetext_loggers():
        """临时静默 WETEXT 规范化日志，避免污染任务输出。"""
        local_saved: list[tuple[logging.Logger, int, bool]] = []
        for local_name in IndexTTS2Engine._WETEXT_LOGGER_NAMES:
            local_logger = logging.getLogger(local_name)
            local_saved.append((local_logger, local_logger.level, local_logger.propagate))
            local_logger.setLevel(logging.ERROR)
            local_logger.propagate = False
        try:
            yield
        finally:
            for local_logger, local_level, local_propagate in local_saved:
                local_logger.setLevel(local_level)
                local_logger.propagate = local_propagate

    @staticmethod
    @contextlib.contextmanager
    def _suppress_wetext_stderr():
        """兜底屏蔽直接写到 stderr 的 WETEXT 输出。"""
        with open(os.devnull, "w", encoding="utf-8") as local_devnull:
            with contextlib.redirect_stderr(local_devnull):
                yield

    def _estimate_duration(self, text: str) -> float:
        """估算默认生成时长（秒）。"""
        chinese = sum(1 for c in text if '\u4e00' <= c <= '\u9fff')
        english = sum(1 for c in text if c.isascii() and c.isalpha())
        return chinese * self._DURATION_COEF_CHINESE + english * self._DURATION_COEF_ENGLISH + self._DURATION_BIAS

    def __init__(self, device_id: Optional[int] = None):
        """初始化语音合成引擎。

        Args:
            device_id: GPU 设备 ID（None=自动最优, 0=GPU0, 1=GPU1, -1=CPU）
        """
        super().__init__()
        self.model_name = self._MODEL_NAME

        if device_id is not None:
            if device_id >= 0:
                self.device = f"cuda:{device_id}"
            else:
                self.device = "cpu"

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        """加载 IndexTTS2 模型资源。"""
        import sys
        from src.common.config import get_models_dir

        # 与 RIFE 相同策略：把 src/engines/ 加入 sys.path，
        # frozen 模式下 __file__ 解析到 _internal/src/engines/，同样能找到 indextts/
        _parent = str(self._CODE_DIR.parent.absolute())
        if _parent not in sys.path:
            sys.path.insert(0, _parent)

        from indextts.infer_v2 import IndexTTS2

        local_checkpoints_dir = get_models_dir() / "indextts" / "checkpoints"
        local_config_path = local_checkpoints_dir / "config.yaml"
        local_model_dir = local_checkpoints_dir

        if not local_config_path.exists():
            raise FileNotFoundError(
                f"IndexTTS2 模型未找到: {local_config_path}\n"
                f"请将模型文件放入 {local_checkpoints_dir}\n"
                f"下载命令: huggingface-hub download IndexTeam/IndexTTS-2 "
                f"--local-dir={local_checkpoints_dir}"
            )

        local_device = device_id if device_id is not None else self.device

        with self._quiet_wetext_loggers(), self._suppress_wetext_stderr():
            self.model = IndexTTS2(
                cfg_path=str(local_config_path),
                model_dir=str(local_model_dir),
                use_fp16=self._INFERENCE_PARAMS["use_fp16"],
                use_cuda_kernel=self._INFERENCE_PARAMS["use_cuda_kernel"],
                device=local_device,
            )
        self._model_source = str(local_config_path)
        self._model_cache_path = str(local_model_dir.resolve())

    def _infer_impl(
        self,
        text: str,
        reference_audio: Path,
        output_dir: Path | None = None,
        emotion_audio: Path | None = None,
        emo_alpha: Optional[float] = None,
        speed: Optional[float] = None,
        duration: Optional[float] = None,
    ) -> dict:
        """执行 IndexTTS2 模型推理。

        Args:
            text: 输入中文文本
            reference_audio: 音色参考音频路径（.wav）
            output_dir: 输出文件路径（可选，默认 ./output_tts.wav）
            emotion_audio: 情感参考音频路径（可选）
            emo_alpha: 情感强度 0-1（可选）
            speed: 语速控制 0.5-1.5（1.0=正常速度，内部转换为 1.72）
            duration: 目标时长（秒）。自动计算 speed 实现精确控制

        Returns:
            输出文件路径（str）
        """
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Text input cannot be empty")

        local_ref_path = Path(reference_audio)
        if not local_ref_path.exists():
            raise FileNotFoundError(f"Reference audio not found: {local_ref_path}")

        local_emo_path = None
        if emotion_audio is not None:
            local_emo_path = Path(emotion_audio)
            if not local_emo_path.exists():
                raise FileNotFoundError(f"Emotion audio not found: {local_emo_path}")

        local_output_path = Path(output_dir) if output_dir else Path("./output_tts.wav")
        if local_output_path.is_dir() or not local_output_path.suffix:
            local_output_path = local_output_path / "output_tts.wav"
        local_output_path.parent.mkdir(parents=True, exist_ok=True)

        local_emo_alpha = emo_alpha if emo_alpha is not None else self._INFERENCE_PARAMS["emo_alpha"]
        if not 0.0 <= local_emo_alpha <= 1.0:
            raise ValueError(f"emo_alpha must be between 0.0 and 1.0, got {local_emo_alpha}")

        local_duration_ratio = 1.72

        if duration is not None and duration > 0:
            local_estimated_duration = self._estimate_duration(text)
            local_speed = local_estimated_duration / duration
            local_speed = max(0.5, min(1.5, local_speed))
            local_duration_ratio = 1.72 + (local_speed - 1.0) * 1.0
        elif speed is not None:
            if not 0.5 <= speed <= 1.5:
                raise ValueError(f"speed must be between 0.5 and 1.5, got {speed}")
            local_duration_ratio = 1.72 + (speed - 1.0) * 1.0

        try:
            with self._quiet_wetext_loggers(), self._suppress_wetext_stderr():
                self.model.infer(
                    spk_audio_prompt=str(local_ref_path),
                    text=text,
                    output_path=str(local_output_path),
                    emo_audio_prompt=str(local_emo_path) if local_emo_path else None,
                    emo_alpha=local_emo_alpha,
                    duration_ratio=local_duration_ratio,
                )
        except Exception as e:
            raise RuntimeError(f"IndexTTS2 synthesis failed: {e}") from e

        if not local_output_path.exists():
            raise RuntimeError(f"Output file was not created: {local_output_path}")

        local_audio, local_sr = sf.read(str(local_output_path))
        local_actual_duration = len(local_audio) / local_sr

        return {
            "path": str(local_output_path),
            "duration": local_actual_duration,
        }

    def _release_resources(self) -> None:
        """释放 IndexTTS2 模型资源。"""
        if self.model is not None:
            del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
