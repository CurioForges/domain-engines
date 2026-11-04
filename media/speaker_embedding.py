"""Pyannote wespeaker 声纹嵌入引擎（说话人确认/纠错用）。
(自 src/engines/speaker_embedding_engine.py 移植,业务逻辑零改动;
HF token 改直读 .env 环境变量——引擎纯净,不回头够 config。)
"""
from __future__ import annotations

import os
from typing import Optional


from ..base import BaseModel, load_local_first

EMB_MIN = 0.4            # 抽声纹最短(秒):更短的片段声纹不可靠,调用方据此不抽


class SpeakerEmbeddingEngine(BaseModel):
    """Pyannote wespeaker 声纹嵌入引擎（说话人确认/纠错用）。
    
    给定一段单声道波形，返回 L2 归一化的说话人嵌入向量；两向量余弦相似度
    越高越可能是同一人。用于把 ASR 段音频与各说话人主参考比对，校正 diar
    把短插话并入主说话人长块的零星错标。
    
    注意：wespeaker 模型要求 16kHz 输入，引擎内部统一重采样——喂错采样率会
    让嵌入失真、不同说话人也"相似"，务必走本引擎而非直接调模型。
    
    接口地址：engines.SpeakerEmbeddingEngine
    
    输入（data 为 JSON 对象）：
      init：构造参数对象，可省略。
      kwargs：推理参数对象，按下方参数填写。
      args：位置参数数组，可省略；与 kwargs 对应同一套推理参数，不重复填写。
    
    构造参数（data.init）：
      device_id：Optional[int]；可省略，默认 None。
    
    构造说明：
    初始化声纹嵌入引擎。
    
    Args:
        device_id: GPU 设备 ID（None=自动最优, 0=GPU0, 1=GPU1, -1=CPU）
    
    推理参数（data.kwargs）：
      audio：由原引擎接口定义；必填。
      sample_rate：int；必填。
    
    参数与结果说明：
    返回音频的 L2 归一化嵌入向量。
    
    Args:
        audio:       **单条** 1-D(或多声道自动取均值)float 波形 → 返回 1 个向量;
                     **或一批等长** 1-D 波形的 list/tuple → 返回向量列表(堆成 (B,1,L) 一次
                     前向)。GPU 单次前向固定开销大(实测 ~227ms),批处理约 50×;等长由调用方保证。
        sample_rate: 采样率,内部统一重采样到 16kHz
    
    返回值：
      原引擎推理结果；具体结构见下方说明。
      普通值直接返回；图像、数组和张量返回引擎域文件引用，可传给后续引擎还原。
    
    执行约定：
      本域内串行完成加载、推理和资源释放；失败返回 execution_failed。
      call_id 可选，用于业务调用去重与取消；不传时采用内核 message_id。
      job_id、attempt、step 为可选审计字段。模型依赖与权重在实际调用时检查。
    """
    HEAVY_INFERENCE = True   # 载权重上 GPU:仅管线上下文可用(base 闸 + 纪律测试对拍)
    VRAM_GB = 1.0            # wespeaker-resnet34 权重 0.02G;< 单卡容量 → 批量可按卡各一份
    ENV = 'speech'

    _MODEL_ID = "pyannote/wespeaker-voxceleb-resnet34-LM"
    _TARGET_SR = 16000

    def __init__(self, device_id: Optional[int] = None):
        """初始化声纹嵌入引擎。

        Args:
            device_id: GPU 设备 ID（None=自动最优, 0=GPU0, 1=GPU1, -1=CPU）
        """
        super().__init__()
        if device_id is not None:
            self.device = f"cuda:{device_id}" if device_id >= 0 else "cpu"

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        import torch
        from pyannote.audio.pipelines.speaker_verification import (
            PretrainedSpeakerEmbedding,
        )

        local_device = device_id if device_id is not None else self.device
        from .pyannote_weights import loading_context

        def _load():
            with loading_context():
                return PretrainedSpeakerEmbedding(self._MODEL_ID,
                    device=torch.device(local_device if local_device else 'cpu'),
                    use_auth_token=os.environ.get('HUGGINGFACE_TOKEN','').strip() or None)

        def _require_token() -> None:
            # token 只是**兜底下载**的前置条件(gated 仓);本地已缓存时离线直载不需要
            if not os.environ.get("HUGGINGFACE_TOKEN", "").strip():
                raise ValueError(
                    f"本地无 {self._MODEL_ID} 缓存,兜底下载需 HuggingFace token。\n"
                    "在 .env 的 HUGGINGFACE_TOKEN 中配置（组装点 config.load 会载入）。")

        # 本地优先:缓存齐则离线直载;缺才联网。(pyannote 分支内 get_model 若返回 None,紧随的
        # .eval() 即抛,不会被当成成功。)
        self.model = load_local_first(
            _load,
            fetch=_require_token, desc="pyannote 声纹嵌入")
        self._model_source = self._MODEL_ID
        self._model_cache_path = os.environ.get('HF_HUB_CACHE','')

    def _infer_impl(self, audio, sample_rate: int):
        """返回音频的 L2 归一化嵌入向量。

        Args:
            audio:       **单条** 1-D(或多声道自动取均值)float 波形 → 返回 1 个向量;
                         **或一批等长** 1-D 波形的 list/tuple → 返回向量列表(堆成 (B,1,L) 一次
                         前向)。GPU 单次前向固定开销大(实测 ~227ms),批处理约 50×;等长由调用方保证。
            sample_rate: 采样率,内部统一重采样到 16kHz
        """
        import numpy as np
        import torch
        if isinstance(audio, (list, tuple)):
            return self._infer_batch(list(audio), sample_rate)

        import torchaudio.functional as AF

        wav = torch.as_tensor(np.asarray(audio), dtype=torch.float32)
        if wav.ndim > 1:
            wav = wav.mean(dim=tuple(range(wav.ndim - 1)))  # 折叠到单声道
        if sample_rate != self._TARGET_SR:
            wav = AF.resample(wav, sample_rate, self._TARGET_SR)

        vec = np.asarray(self.model(wav.reshape(1, 1, -1))).reshape(-1)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    def _infer_batch(self, audios: list, sample_rate: int, chunk: int = 256) -> list:
        """一批**等长**单声道波形 → L2 归一化嵌入列表。堆成 (B,1,L) 分块一次前向(约 50× 于逐条)。
        返回顺序与输入一致;可 pickle(np 数组列表),满足子进程 RPC 契约。"""
        import numpy as np
        import torch
        import torchaudio.functional as AF

        dev = torch.device(self.device if "cuda" in str(self.device) else "cpu")
        out: list = []
        for i in range(0, len(audios), chunk):
            blk = np.stack([np.asarray(a, dtype="float32") for a in audios[i:i + chunk]])  # (b, L)
            wav = torch.as_tensor(blk, dtype=torch.float32)
            if sample_rate != self._TARGET_SR:
                wav = AF.resample(wav, sample_rate, self._TARGET_SR)
            with torch.no_grad():
                mat = np.asarray(self.model(wav.unsqueeze(1).to(dev)))   # (b,1,L) → (b, D)
            mat = mat.reshape(mat.shape[0], -1)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            out.extend((mat / norms).astype("float32"))
        return out

