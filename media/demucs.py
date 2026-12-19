"""Demucs 音频源分离引擎(htdemucs)。

引擎**只管单段单卡推理**(``_infer_impl``:一条音频 → 各 stem wav),不负责任务拆分。多卡提速的
纯切分/拼接原语在 units 层(``units/audio_split.py`` 的 ``split_audio`` / ``merge_stems``,不碰引擎),
"切段→并发跑引擎→拼回"的编排在步骤层(S01)。旧的"引擎内部 ThreadPoolExecutor + peer 模型 +
盲切中点"双卡逻辑已移除,并发统一走基类 ``map_concurrent``。
"""
from ..base import BaseModel, load_local_first
from typing import Union, Optional
from pathlib import Path
import torch
import soundfile as sf
# demucs 包(及其依赖 dora)在 import 时调 logging.config.dictConfig,会关停全进程
# logging handler——延迟到载入/推理时导入(sink 已另有免疫,此举兼为启动减重)。


class DemucsEngine(BaseModel[dict[str, str]]):
    """Demucs 模型引擎 - 音频源分离(单段单卡;多卡提速编排见 units/audio_split.py)。
    
    接口地址：engines.DemucsEngine
    
    输入（data 为 JSON 对象）：
      init：构造参数对象，可省略。
      kwargs：推理参数对象，按下方参数填写。
      args：位置参数数组，可省略；与 kwargs 对应同一套推理参数，不重复填写。
    
    构造参数（data.init）：
      device_id：Optional[int]；可省略，默认 None。
    
    构造说明：
    初始化推理引擎。
    
    Args:
        device_id: GPU 设备 ID（None=自动最优, 0=GPU0, 1=GPU1, -1=CPU）
    
    推理参数（data.kwargs）：
      input_data：Union[str, Path]；必填。
      output_dir：Union[str, Path, None]；可省略，默认 None。
      sample_rate：Optional[int]；可省略，默认 None。
    
    参数与结果说明：
    对**一段**音频做 htdemucs 分离,各 stem 落 wav,返回 ``{stem: 路径}``。
    
    无状态、单段单卡;切分/拼接原语在 units/audio_split.py、编排在 S01,引擎只推理不管拆分。
    
    返回值：
      dict[str, str]
      普通值直接返回；图像、数组和张量返回引擎域文件引用，可传给后续引擎还原。
    
    执行约定：
      本域内串行完成加载、推理和资源释放；失败返回 execution_failed。
      call_id 可选，用于业务调用去重与取消；不传时采用内核 message_id。
      job_id、attempt、step 为可选审计字段。模型依赖与权重在实际调用时检查。
    """

    ENV = 'hf4-media'
    HEAVY_INFERENCE = True   # 载权重上 GPU:任意域可调用(执行槽串行)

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

    @staticmethod
    def _apply_vocals_gate(wav_path: "Path") -> None:
        """用 FFmpeg agate 滤镜对 vocals WAV 做带过渡的噪声门，原路径覆盖。

        threshold=0.001（≈-60dB）：低于此 RMS 的段视为静音。
        attack=200ms / release=200ms：开门/关门渐变时长，消除硬切咔哒声。
        range=0：门完全关闭时输出为零（全静音）。
        detection=rms：与原实现保持一致，按 RMS 判断。
        """
        import subprocess, shutil
        from pathlib import Path as _Path

        tmp = _Path(str(wav_path) + ".gate_tmp.wav")
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(wav_path),
                "-af", "agate=threshold=0.001:attack=200:release=200:range=0:detection=rms",
                str(tmp),
            ],
            check=True,
            capture_output=True,
        )
        shutil.move(str(tmp), str(wav_path))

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

        # 本地优先:get_model 先查 HF(本机从无 HF 版)失败再回落 legacy 源的 torch hub 本地缓存。
        # 离线下 HF 查询即刻失败直落本地缓存——断网实测 48.8s vs 基线 3.4s 的差全是 HF 退避重试。
        self.model = load_local_first(
            lambda: demucs.pretrained.get_model(self.model_name), desc=f"Demucs {self.model_name}")

        # 将模型移动到指定设备
        self.model = self.model.to(local_device)

        # 设为推理/评估模式
        self.model.eval()
        self._model_source = str(self.model_name)
        local_torch_hub_dir = Path(torch.hub.get_dir()).resolve()
        local_ckpt_dir = local_torch_hub_dir / "checkpoints"
        # Demucs 预训练权重实际落在 torch hub 的 checkpoints 子目录。
        self._model_cache_path = str(local_ckpt_dir if local_ckpt_dir.exists() else local_torch_hub_dir)

    def _infer_impl(
        self,
        input_data: Union[str, Path],
        output_dir: Union[str, Path, None] = None,
        sample_rate: Optional[int] = None,
        outputs: Optional[dict[str, str]] = None,
        output_format: Optional[str] = None,
    ) -> dict[str, str]:
        """对**一段**音频做 htdemucs 分离,各 stem 落 wav,返回 ``{stem: 路径}``。

        无状态、单段单卡;切分/拼接原语在 units/audio_split.py、编排在 S01,引擎只推理不管拆分。
        """
        from demucs.apply import apply_model

        path = Path(input_data)
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {path}")

        audio, file_sr = sf.read(str(path), dtype="float32")
        if audio.ndim == 1:
            wav = torch.from_numpy(audio).unsqueeze(0).repeat(2, 1)   # 单声道 → 立体声
        else:
            wav = torch.from_numpy(audio.T)                           # (samples,ch) → (ch,samples)
        sr = file_sr
        if file_sr != self._TARGET_SAMPLE_RATE:
            wav = self._resample(wav, file_sr, self._TARGET_SAMPLE_RATE)
            sr = self._TARGET_SAMPLE_RATE

        wav = wav.cpu()                                # apply_model 逐块搬 GPU,整段留 CPU 控显存
        if wav.dim() == 1:
            wav = wav.unsqueeze(0).unsqueeze(0)
        elif wav.dim() == 2:
            wav = wav.unsqueeze(0)                     # → (batch=1, ch, samples)

        dur = wav.shape[-1] / sr
        shifts = 1 if dur >= 3600 else self._INFERENCE_PARAMS["shifts"]   # 超长音频降 shifts 控 tensor
        sources = apply_model(
            self.model, wav, shifts=shifts, device=self.device,
            split=self._INFERENCE_PARAMS["split"],
            segment=self._INFERENCE_PARAMS["segment"],
            overlap=self._INFERENCE_PARAMS["overlap"],
            progress=self._INFERENCE_PARAMS["progress"],
        ).squeeze(0)                                   # (sources, ch, samples)

        out_dir = Path(output_dir) if output_dir else path.parent / f"{path.stem}_stems"
        if outputs is None:
            out_dir.mkdir(parents=True, exist_ok=True)
        if outputs is not None:
            missing = set(self.model.sources) - set(outputs)
            if missing:
                raise ValueError(f"outputs missing stems: {sorted(missing)}")
        result: dict[str, str] = {}
        for i, stem in enumerate(self.model.sources):
            op = Path(outputs[stem]) if outputs is not None else out_dir / f"{path.stem}_{stem}.wav"
            fmt = (output_format or op.suffix.lstrip(".") or "WAV").upper()
            sf.write(str(op), sources[i].cpu().numpy().T, sr, format=fmt)         # (ch,samples) → (samples,ch)
            if stem == "vocals":
                self._apply_vocals_gate(op)
            result[stem] = str(op)
        return result
