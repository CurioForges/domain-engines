from .base import BaseModel, DeviceType
from typing import Any, Union, Optional
from pathlib import Path
import torch
import soundfile as sf
from demucs.apply import apply_model

class DemucsEngine(BaseModel):
    """Demucs 模型引擎 - 音频源分离。

    完全由引擎控制：
    - 模型选择 (htdemucs)
    - 推理参数（自动检测采样率）
    - 设备管理（自动选最优GPU）

    用户只需：传入音频 → 获取输出
    """

    # 内部配置（外部不可改动，但可控制质量）
    _MODEL_NAME = "htdemucs"  # 使用的模型
    _TARGET_SAMPLE_RATE = 44100  # htdemucs 原生采样率

    # 推理参数 - 为最大质量优化
    _INFERENCE_PARAMS = {
        "shifts": 1,
        "split": True,
        "segment": None,  # None = 使用模型原生 chunk size（~7.8s），waveform 在 CPU 逐块送 GPU
        "overlap": 0.25,
        "progress": False,
    }

    def __init__(self, device_id: Optional[int] = None):
        """初始化推理引擎。

        Args:
            device_id: GPU 设备 ID（None=自动最优, 0=GPU0, 1=GPU1, -1=CPU）
        """
        super().__init__()
        self.model_name = self._MODEL_NAME

        # 如果指定了设备，覆盖自动选择的默认设备
        if device_id is not None:
            if device_id >= 0:
                self.device = f"cuda:{device_id}"
            else:
                self.device = "cpu"

    def _resample(self, waveform: torch.Tensor, src_sr: int, tgt_sr: int) -> torch.Tensor:
        """重采样音频。

        Args:
            waveform: 输入波形 (channels, samples)
            src_sr: 源采样率
            tgt_sr: 目标采样率

        Returns:
            重采样后的波形
        """
        if src_sr == tgt_sr:
            return waveform

        # 计算重采样比例
        local_ratio = tgt_sr / src_sr
        local_new_length = int(waveform.shape[1] * local_ratio)

        # 使用线性插值重采样
        import torch.nn.functional as F
        local_resampled = F.interpolate(
            waveform.unsqueeze(0),
            size=local_new_length,
            mode='linear',
            align_corners=False
        ).squeeze(0)

        return local_resampled

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        """加载 Demucs 模型资源。

        按基类规则，必须：
        1. 将模型实例赋值给 self.model
        2. 将模型移动到指定设备
        3. 将模型设为 eval 模式
        """
        import demucs.pretrained

        # 若未指定设备，使用初始化时自动选择的设备
        local_device = device_id if device_id is not None else self.device

        # 从预训练模型加载 Demucs
        self.model = demucs.pretrained.get_model(self.model_name)

        # 将模型移动到指定设备
        self.model = self.model.to(local_device)

        # 设为推理/评估模式
        self.model.eval()
        self._model_source = str(self.model_name)
        local_torch_hub_dir = Path(torch.hub.get_dir()).resolve()
        local_ckpt_dir = local_torch_hub_dir / "checkpoints"
        # Demucs 预训练权重实际落在 torch hub 的 checkpoints 子目录。
        self._model_cache_path = str(local_ckpt_dir if local_ckpt_dir.exists() else local_torch_hub_dir)

    def _infer_impl(self, input_data: Union[str, Path, torch.Tensor], output_dir: Union[str, Path, None] = None, sample_rate: Optional[int] = None) -> Union[dict[str, Any], dict[str, str]]:
        """执行 Demucs 模型推理。支持文件路径和张量两种输入。

        按基类规则，必须保持无状态：
        - 禁止修改 self.xxx 属性
        - 仅使用局部变量存储中间结果
        - 通过参数接收输入，通过 return 返回结果

        Args:
            input_data: 输入数据，可以是：
                - 音频文件路径（str 或 Path）-> 返回输出文件路径
                - torch.Tensor 张量（channels, samples）-> 返回张量字典
            output_dir: 输出目录（仅在输入为文件路径时有效）。
                       如不指定，将在输入文件同目录创建 {file}_stems 文件夹
            sample_rate: 采样率（仅在输入为张量时有效），默认 16000 Hz

        Returns:
            - 若输入为文件路径：dict[str, str]，键为音轨名，值为输出文件路径
            - 若输入为张量：dict[str, torch.Tensor]，键为音轨名，值为输出张量
        """
        # 检查输入类型并分别处理
        if isinstance(input_data, (str, Path)):
            return self._infer_tensor(input_data, output_dir, sample_rate, save_files=True)
        elif isinstance(input_data, torch.Tensor):
            return self._infer_tensor(input_data, output_dir, sample_rate, save_files=False)
        else:
            raise TypeError(f"Unsupported input type: {type(input_data)}")

    def _infer_tensor(self, waveform: Union[str, Path, torch.Tensor], output_dir: Union[str, Path, None] = None, sample_rate: Optional[int] = None, save_files: bool = False) -> dict:
        """执行张量推理的内部方法。

        Args:
            waveform: 输入音频张量或文件路径
            output_dir: 输出目录（可选）
            sample_rate: 采样率（文件输入时自动检测，张量输入默认16000）
            save_files: 是否保存为文件

        Returns:
            推理结果
        """
        # 如果是文件路径，先加载音频
        local_audio_path = None
        if isinstance(waveform, (str, Path)):
            local_audio_path = Path(waveform)
            if not local_audio_path.exists():
                raise FileNotFoundError(f"Audio file not found: {local_audio_path}")

            # 加载音频
            local_audio_data, local_file_sample_rate = sf.read(str(local_audio_path), dtype="float32")  # pyright: ignore[reportGeneralTypeIssues]
            sample_rate = local_file_sample_rate

            # 转换为 torch 张量，形状为 (channels, samples)
            if local_audio_data.ndim == 1:
                # 单声道转立体声
                local_audio_tensor = torch.from_numpy(local_audio_data).unsqueeze(0).repeat(2, 1)
            else:
                # (samples, channels) -> (channels, samples)
                local_audio_tensor = torch.from_numpy(local_audio_data.T)

            # 自动重采样到引擎的最优采样率
            if local_file_sample_rate != self._TARGET_SAMPLE_RATE:
                # 重采样
                local_audio_tensor = self._resample(
                    local_audio_tensor,
                    local_file_sample_rate,
                    self._TARGET_SAMPLE_RATE
                )
                sample_rate = self._TARGET_SAMPLE_RATE

            waveform = local_audio_tensor

        # waveform 保留在 CPU；apply_model 通过 device 参数逐块搬运，
        # 避免整段长音频一次性占满显存。
        local_waveform = waveform.cpu()

        # 确保输入格式正确：apply_model 需要 (batch, channels, samples)
        if local_waveform.dim() == 1:
            local_waveform = local_waveform.unsqueeze(0).unsqueeze(0)
        elif local_waveform.dim() == 2:
            local_waveform = local_waveform.unsqueeze(0)

        local_sources = apply_model(
            self.model,
            local_waveform,
            shifts=self._INFERENCE_PARAMS["shifts"],
            split=self._INFERENCE_PARAMS["split"],
            segment=self._INFERENCE_PARAMS["segment"],
            overlap=self._INFERENCE_PARAMS["overlap"],
            progress=self._INFERENCE_PARAMS["progress"],
            device=self.device,
        )

        # 构建返回结果（仅使用局部变量）
        local_stems = self.model.sources
        local_result = {}

        # local_sources 形状: (batch=1, sources, channels, samples)
        # 移除 batch 维度
        local_sources = local_sources.squeeze(0)

        for i, stem in enumerate(local_stems):
            local_result[stem] = local_sources[i].cpu().detach()

        # 如果需要保存文件
        if save_files and local_audio_path is not None:
            # 确定输出目录
            if output_dir is None:
                local_output_dir = local_audio_path.parent / f"{local_audio_path.stem}_stems"
            else:
                local_output_dir = Path(output_dir)

            local_output_dir.mkdir(parents=True, exist_ok=True)

            # 保存结果文件
            local_output_paths = {}
            for stem_name, stem_audio in local_result.items():
                local_output_path = local_output_dir / f"{local_audio_path.stem}_{stem_name}.wav"
                # stem_audio 形状: (channels, samples)，需要转置为 (samples, channels)
                local_audio_np = stem_audio.numpy().T
                sf.write(str(local_output_path), local_audio_np, sample_rate)
                local_output_paths[stem_name] = str(local_output_path)

            return local_output_paths

        # 返回张量结果（使用检测到的采样率或默认值）
        if sample_rate is None:
            sample_rate = 16000  # 张量输入的默认采样率
        local_result["sample_rate"] = sample_rate
        return local_result

    def _release_resources(self) -> None:
        """释放 Demucs 模型资源。

        按基类规则，执行框架特定的清理操作。
        基类已处理 _is_loaded 状态标记，无需在此重置。
        """
        if self.model is not None:
            del self.model

        # 清空 GPU 显存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()