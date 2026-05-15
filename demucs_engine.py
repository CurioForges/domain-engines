from .base import BaseModel, DeviceType
from typing import Any, Union, Optional
from pathlib import Path
import threading
import torch
import soundfile as sf
from demucs.apply import apply_model

# 全局锁：防止多 job 并发时各自借用对方的卡，导致 4 份模型同时在显存
_DUAL_GPU_LOCK = threading.Lock()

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

    # 推理参数 - 最高质量
    _INFERENCE_PARAMS = {
        "shifts": 4,     # 随机时移次数：多次推理取均值，减少 bleed artifact（代价：耗时约 4x）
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

    # ── vocals 轨 RMS 帧门：硬归零 Demucs bleed 残余 ───────────────────────
    _VOCALS_GATE_FRAME_MS: int = 200      # 帧长：均摊单样本尖峰
    _VOCALS_GATE_FLOOR_DB: float = -35.0  # 低于此帧 RMS 则归零
    _VOCALS_GATE_SMOOTH_FRAMES: int = 5   # 包络平滑窗口（帧数），防咔哒声

    def _apply_vocals_gate(self, audio_np: "Any", sr: int) -> "Any":
        """对 vocals numpy 数组应用 RMS 帧门，静音区硬归零。

        Args:
            audio_np: float32 numpy array，shape (samples,) 或 (channels, samples)
            sr: 采样率

        Returns:
            同形状的 numpy array，静音帧已归零
        """
        import numpy as np

        squeeze = audio_np.ndim == 1
        if squeeze:
            audio_np = audio_np[np.newaxis, :]  # (1, samples)

        frame_len = int(sr * self._VOCALS_GATE_FRAME_MS / 1000)
        n_frames = audio_np.shape[-1] // frame_len
        threshold_linear = 10 ** (self._VOCALS_GATE_FLOOR_DB / 20.0)

        gate = np.zeros(n_frames, dtype=np.float32)
        for i in range(n_frames):
            chunk = audio_np[:, i * frame_len : (i + 1) * frame_len]
            rms = float(np.sqrt(np.mean(chunk.astype(np.float32) ** 2) + 1e-12))
            gate[i] = 1.0 if rms >= threshold_linear else 0.0

        k = self._VOCALS_GATE_SMOOTH_FRAMES
        if k > 1:
            padded = np.pad(gate, (k // 2, k // 2), mode="edge")
            smooth = np.array(
                [padded[j : j + k].max() for j in range(len(gate))],
                dtype=np.float32,
            )
        else:
            smooth = gate

        result = audio_np.copy()
        for i in range(n_frames):
            result[:, i * frame_len : (i + 1) * frame_len] *= smooth[i]
        tail = n_frames * frame_len
        if tail < result.shape[-1] and n_frames > 0:
            result[:, tail:] *= smooth[-1]

        return result.squeeze(0) if squeeze else result

    def _resample(self, waveform: torch.Tensor, src_sr: int, tgt_sr: int) -> torch.Tensor:
        """重采样音频（多相滤波器，无混叠失真）。

        Args:
            waveform: 输入波形 (channels, samples)
            src_sr: 源采样率
            tgt_sr: 目标采样率

        Returns:
            重采样后的波形
        """
        if src_sr == tgt_sr:
            return waveform

        import torchaudio
        resampler = torchaudio.transforms.Resample(
            orig_freq=src_sr,
            new_freq=tgt_sr,
            resampling_method="sinc_interp_kaiser",
        ).to(waveform.device)
        return resampler(waveform)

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

        # 根据音频时长动态调整推理参数，防止长音频 OOM
        # apply_model 每个 shift 在 CPU 侧积累一份完整输出 tensor（≈ duration_sec × 2ch × 4stems × 4B）
        # 44 分钟音频 × shifts=4 × 双卡并发 ≈ 30GB+ 系统 RAM → OOM Killer
        audio_duration_sec = local_waveform.shape[-1] / (sample_rate or self._TARGET_SAMPLE_RATE)
        if audio_duration_sec >= 3600:      # ≥ 60 分钟：单卡 shifts=1，防止 RAM 爆炸
            total_shifts = 1
            _force_single_gpu = True
        elif audio_duration_sec >= 1200:    # ≥ 20 分钟：单卡 shifts=4，禁用双卡
            total_shifts = self._INFERENCE_PARAMS["shifts"]
            _force_single_gpu = True
        else:                               # < 20 分钟：允许双卡加速
            total_shifts = self._INFERENCE_PARAMS["shifts"]
            _force_single_gpu = False

        _apply_kwargs = dict(
            split=self._INFERENCE_PARAMS["split"],
            segment=self._INFERENCE_PARAMS["segment"],
            overlap=self._INFERENCE_PARAMS["overlap"],
            progress=self._INFERENCE_PARAMS["progress"],
        )

        # 双卡并发：将 shifts 均分到两张 GPU，各跑 shifts//2，最终取均值。
        # 统计上等价于单卡 shifts=total_shifts，耗时约减半。
        # 如果检测到的 CUDA 设备少于 2 张，或音频过长，退化为单卡全量 shifts。
        from src.common import logger as _logger

        peer_device: str | None = None
        n_cuda = torch.cuda.device_count() if torch.cuda.is_available() else 0
        _logger.info(
            "Demucs 设备检测: self.device=%s cuda_count=%d duration=%.1fs shifts=%d force_single=%s",
            self.device, n_cuda, audio_duration_sec, total_shifts, _force_single_gpu,
            layer="MODEL", component="DemucsEngine",
        )
        if n_cuda >= 2 and not _force_single_gpu:
            self_idx = int(self.device.split(":")[-1]) if ":" in self.device else 0
            peer_idx = next(i for i in range(n_cuda) if i != self_idx)
            peer_device = f"cuda:{peer_idx}"

        if peer_device is not None and _DUAL_GPU_LOCK.acquire(blocking=False):
            # 获得锁：本 job 独占双卡推理窗口，避免并发 job 各自借卡导致 4 份模型同时占显存
            try:
                import demucs.pretrained
                from concurrent.futures import ThreadPoolExecutor

                shifts_a = total_shifts // 2
                shifts_b = total_shifts - shifts_a
                # 用官方 API 加载 peer 模型，避免 CUDA tensor deepcopy 的未定义行为
                peer_model = demucs.pretrained.get_model(self._MODEL_NAME).to(peer_device)
                peer_model.eval()

                _logger.info(
                    "Demucs 双卡并发启动: %s×%d + %s×%d",
                    self.device, shifts_a, peer_device, shifts_b,
                    layer="MODEL", component="DemucsEngine",
                )

                def _run(model: "torch.nn.Module", device: str, shifts: int) -> "torch.Tensor":
                    return apply_model(model, local_waveform, shifts=shifts, device=device, **_apply_kwargs)

                try:
                    with ThreadPoolExecutor(max_workers=2) as _pool:
                        _fa = _pool.submit(_run, self.model, self.device, shifts_a)
                        _fb = _pool.submit(_run, peer_model, peer_device, shifts_b)
                        result_a = _fa.result()
                        result_b = _fb.result().to(result_a.device)
                    local_sources = (result_a * shifts_a + result_b * shifts_b) / total_shifts
                except Exception as _dual_err:
                    _logger.warning(
                        "Demucs 双卡推理失败，退化为单卡: %s",
                        _dual_err,
                        layer="MODEL", component="DemucsEngine",
                    )
                    local_sources = apply_model(
                        self.model,
                        local_waveform,
                        shifts=total_shifts,
                        device=self.device,
                        **_apply_kwargs,
                    )
                finally:
                    del peer_model
                    torch.cuda.empty_cache()
            finally:
                _DUAL_GPU_LOCK.release()
        else:
            if peer_device is not None:
                # 未能获得双卡锁（另一个 job 正在使用双卡）→ 退化为单卡
                _logger.info(
                    "Demucs 双卡锁已被占用，降级为单卡: %s shifts=%d",
                    self.device, total_shifts,
                    layer="MODEL", component="DemucsEngine",
                )
            else:
                _logger.info(
                    "Demucs 单卡模式: %s shifts=%d",
                    self.device, total_shifts,
                    layer="MODEL", component="DemucsEngine",
                )
            local_sources = apply_model(
                self.model,
                local_waveform,
                shifts=total_shifts,
                device=self.device,
                **_apply_kwargs,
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
                local_audio_np = stem_audio.numpy()  # (channels, samples)
                if stem_name == "vocals":
                    local_audio_np = self._apply_vocals_gate(local_audio_np, sample_rate)
                sf.write(str(local_output_path), local_audio_np.T, sample_rate)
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