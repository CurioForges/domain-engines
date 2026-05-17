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
        "shifts": 1,     # 随机时移次数：多次推理取均值，减少 bleed artifact（代价：耗时约 4x）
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
    _VOCALS_GATE_FLOOR_DB: float = -60.0  # 低于此帧 RMS 则归零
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

        # waveform 保留在 CPU；apply_model 逐块搬运，避免整段占满显存
        # chunk_b 会在双卡路径里单独搬到 peer GPU
        local_waveform = waveform.cpu()

        # 确保输入格式正确：apply_model 需要 (batch, channels, samples)
        if local_waveform.dim() == 1:
            local_waveform = local_waveform.unsqueeze(0).unsqueeze(0)
        elif local_waveform.dim() == 2:
            local_waveform = local_waveform.unsqueeze(0)

        # ≥ 60 分钟的超长音频：单卡也降低 shifts，避免积累 tensor 过大
        audio_duration_sec = local_waveform.shape[-1] / (sample_rate or self._TARGET_SAMPLE_RATE)
        total_shifts = 1 if audio_duration_sec >= 3600 else self._INFERENCE_PARAMS["shifts"]

        _apply_kwargs = dict(
            split=self._INFERENCE_PARAMS["split"],
            segment=self._INFERENCE_PARAMS["segment"],
            overlap=self._INFERENCE_PARAMS["overlap"],
            progress=self._INFERENCE_PARAMS["progress"],
        )

        # 双卡策略：按时间轴将音频切成两半，各送一张 GPU 并行推理，最后在交叠区交叉淡化拼接。
        # 相比 shifts 切分（每张卡处理完整音频）：每张卡输出 tensor 减半，峰值内存与单卡相当。
        from src.common import logger as _logger

        peer_device: str | None = None
        n_cuda = torch.cuda.device_count() if torch.cuda.is_available() else 0
        _logger.info(
            "Demucs 设备检测: self.device=%s cuda_count=%d duration=%.1fs shifts=%d",
            self.device, n_cuda, audio_duration_sec, total_shifts,
            layer="MODEL", component="DemucsEngine",
        )
        if n_cuda >= 2:
            self_idx = int(self.device.split(":")[-1]) if ":" in self.device else 0
            peer_idx = next(i for i in range(n_cuda) if i != self_idx)
            peer_device = f"cuda:{peer_idx}"

        if peer_device is not None and _DUAL_GPU_LOCK.acquire(blocking=False):
            # 获得锁：同一时刻只有一个 job 使用双卡，避免 peer 模型重复占显存
            try:
                import demucs.pretrained
                from concurrent.futures import ThreadPoolExecutor

                # 按中点切分，两侧各延伸 half_ov 秒形成交叠区，总交叠 xfade = 2×half_ov
                # chunk_a: [0, mid+half_ov)，chunk_b: [mid-half_ov, total)
                # 共同区域: [mid-half_ov, mid+half_ov)，长度 xfade
                total_samples = local_waveform.shape[-1]
                mid = total_samples // 2
                half_ov = min(int(self._TARGET_SAMPLE_RATE * 5), mid // 4)  # 每侧 5 秒
                xfade = 2 * half_ov  # 交叠区总长（cross_a / cross_b 各覆盖这段）

                chunk_a = local_waveform[:, :, : mid + half_ov].to(self.device)   # [0, mid+half_ov)，一次性搬到 cuda:0（~1GB）
                chunk_b = local_waveform[:, :, mid - half_ov :].to(peer_device)  # [mid-half_ov, total)，一次性搬到 cuda:1（~1GB）

                peer_model = None
                peer_model = demucs.pretrained.get_model(self._MODEL_NAME).to(peer_device)
                peer_model.eval()

                _logger.info(
                    "Demucs 双卡音频切分: %s[前半] + %s[后半] shifts=%d xfade=%.1fs",
                    self.device, peer_device, total_shifts,
                    xfade / self._TARGET_SAMPLE_RATE,
                    layer="MODEL", component="DemucsEngine",
                )

                def _run_chunk(model: "torch.nn.Module", chunk: "torch.Tensor", device: str) -> "torch.Tensor":
                    return apply_model(model, chunk, shifts=total_shifts, device=device, **_apply_kwargs)

                try:
                    with ThreadPoolExecutor(max_workers=2) as _pool:
                        _fa = _pool.submit(_run_chunk, self.model, chunk_a, self.device)
                        _fb = _pool.submit(_run_chunk, peer_model, chunk_b, peer_device)
                        result_a = _fa.result()                      # (1,src,ch,mid+ov) on cuda:0
                        result_b = _fb.result().to(result_a.device)  # cuda:1 → cuda:0

                    # 输入 chunk 和 peer 模型不再需要，立即释放腾出显存
                    del chunk_a, chunk_b
                    del peer_model
                    peer_model = None
                    torch.cuda.empty_cache()
                    # cuda:0 此时：model(~0.5GB) + result_a(~4GB) + result_b(~4GB) ≈ 8.5GB

                    dev = result_a.device
                    _t = torch.linspace(0.0, 1.0, xfade, device=dev)
                    fade_out = torch.cos(_t * (torch.pi / 2)).view(1, 1, 1, -1)
                    fade_in  = torch.sin(_t * (torch.pi / 2)).view(1, 1, 1, -1)
                    n_src = result_a.shape[1]
                    n_ch  = result_a.shape[2]

                    # CPU 预分配最终输出；逐 stem 拼接后立即搬 CPU，
                    # 每次只在 cuda:0 持有一个 stem（~2GB），避免全量 cat 把峰值推到 17GB+
                    local_sources = torch.zeros(1, n_src, n_ch, total_samples, dtype=result_a.dtype)
                    for s in range(n_src):
                        blend_s = (result_a[:, s:s+1, :, -xfade:] * fade_out +
                                   result_b[:, s:s+1, :, :xfade]  * fade_in)
                        stem_s = torch.cat([
                            result_a[:, s:s+1, :, :-xfade],
                            blend_s,
                            result_b[:, s:s+1, :, xfade:],
                        ], dim=-1)   # (1,1,ch,total) ~2GB on cuda:0
                        local_sources[:, s:s+1, :, :] = stem_s.cpu()
                        del blend_s, stem_s
                    # 峰值：result_a(4) + result_b(4) + model(0.5) + stem_s(2) ≈ 10.5GB ✓

                    del result_a, result_b
                    torch.cuda.empty_cache()
                except Exception as _dual_err:
                    _logger.warning(
                        "Demucs 双卡推理失败，退化为单卡: %s",
                        _dual_err,
                        layer="MODEL", component="DemucsEngine",
                    )
                    # 先清干净显存（peer 模型 + OOM 碎片），再跑 fallback
                    if peer_model is not None:
                        del peer_model
                        peer_model = None
                    torch.cuda.empty_cache()
                    local_sources = apply_model(
                        self.model, local_waveform,
                        shifts=total_shifts, device=self.device, **_apply_kwargs,
                    )
                finally:
                    if peer_model is not None:
                        del peer_model
                    torch.cuda.empty_cache()
            finally:
                _DUAL_GPU_LOCK.release()
        else:
            if peer_device is not None:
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
                self.model, local_waveform,
                shifts=total_shifts, device=self.device, **_apply_kwargs,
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