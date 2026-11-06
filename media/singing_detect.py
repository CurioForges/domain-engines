"""SingingDetectEngine: 唱/说判别(**BEATs iter3+**,AudioSet 音频打标,SOTA 级 mAP≈0.5)。

**只做一件事**:给一个音频片段(一段,已由上游定好边界)出**官方四标签概率**——
``{speech, singing, choir, rapping, music}``,概率经官方接口 ``self.model(wav, wav_lens)`` 取得。
**引擎不判唱说**:比大小/阈值/边界都在管线算法层(``pipelines/video/units/voice_segment.py``:
整轨能量切 → MFCC 变点 → 逐段送本引擎 → 按"特化人声 ⊆ 说话"抑制大类说话后再四标签比大小)。
引擎只出模型概率(铁律:阈值住算法层);``choir`` 与四标签同源输出,**当前判定不消费它**。

⚠ **别拆池化层逐帧取概率**:官方微调头对 patch 维求 logits 均值后才 sigmoid,只有池化后的值受过训练
监督;逐 patch 的 sigmoid 是未校准的内部量。且实测**节奏类标签依赖窗内上下文**——同一段说唱,官方整段
输出 rapping=0.40,按 patch 拆开后逐帧只有 0.0005。(旧"滑窗逐帧扫描 + 阈值级联 + 本片自校准"整套已删:
边界由平滑概率曲线定,系统性不准;现由算法层先定边界再整段判,见 memory project_singing_detect_threshold。)
⚠ **切勿手搓前向**:``preprocess(source, fbank_mean=15.41663, fbank_std=6.55582)`` 的第二个位置参数是
**fbank_mean 而非 wav_lens**(与 ``forward(wav, wav_lens, ...)`` 不同),误传会把归一化均值从 15.4 换成 1.0,
特征整体平移、所有标签概率失真(曾据此得出"rapping 全片为 0"的错误结论)。

- 走 **speechbrain 的 BEATs 实现**(``speechbrain.lobes.models.beats.BEATs``,已随 speechbrain 装):载
  AudioSet-**微调**权重(cfg.finetuned_model=True → 内建 527 类 predictor 头),forward 直出 sigmoid 527 类概率。
  权重:``checkpoints/beats/BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt``(~350MB,HF: WeiChihChen/…)。
- GPU 重引擎(HEAVY_INFERENCE=True):批量走 ``map_concurrent``(每卡独立子进程);单次推理默认也走子进程。
  **输入须封顶**:BEATs 自注意力 O(L²),超长片直送爆内存(见 ``_MAX_INFER_SEC``)。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Union


logger = logging.getLogger(__name__)
from ..base import BaseModel, fetch_hf, load_local_first, models_dir

# 目标类的 AudioSet mid(machine id)。**BEATs 微调头的输出顺序按 checkpoint['label_dict']**(官方文档:
# label_dict[输出idx]=mid),**不是**标准 csv 的 0/27/137 序——故运行时从 label_dict 反查真实输出位置。
_TARGET_MIDS = {"speech": "/m/09x0r", "singing": "/m/015lz1", "choir": "/m/0l14jd",
                "rapping": "/m/06bxc", "music": "/m/04rlf"}


class SingingDetectEngine(BaseModel[dict]):
    """BEATs iter3+ 音频打标:一段音频 → 官方四标签概率(判定在算法层)。仅管线上下文可用(重推理闸)。
    
    接口地址：engines.SingingDetectEngine
    
    输入（data 为 JSON 对象）：
      init：构造参数对象，可省略。
      kwargs：推理参数对象，按下方参数填写。
      args：位置参数数组，可省略；与 kwargs 对应同一套推理参数，不重复填写。
    
    构造参数（data.init）：
      device_id：Optional[int]；可省略，默认 None。
    
    推理参数（data.kwargs）：
      input_data：Union[str, Path, 'np.ndarray']；必填。
    
    参数与结果说明：
    一段音频(wav 路径 / 16kHz mono float32 数组)→ ``{speech, singing, choir, rapping, music}``
    官方标签概率。**不判唱说**:抑制、比大小与边界都在管线算法层(见模块文档)。
    
    返回值：
      dict
      普通值直接返回；图像、数组和张量返回引擎域文件引用，可传给后续引擎还原。
    
    执行约定：
      本域内串行完成加载、推理和资源释放；失败返回 execution_failed。
      call_id 可选，用于业务调用去重与取消；不传时采用内核 message_id。
      job_id、attempt、step 为可选审计字段。模型依赖与权重在实际调用时检查。
    """

    HEAVY_INFERENCE = True     # 载权重上 GPU:base 闸 + 内核纪律检查对拍,仅管线执行上下文可用
    ENV = 'speech'
    VRAM_GB = 1.5              # BEATs 单实例峰值

    _SR = 16000               # BEATs fbank 采样率
    _MIN_SAMPLES = _SR        # 最小安全输入长度(1 秒):极短单元循环平铺到此,免 patch 帧数不足
    _MAX_INFER_SEC = 30.0     # 整段模式的最大安全长度(秒):BEATs 自注意力 O(L²),超长片直送 OOM
    _MAX_SAMPLES = int(_MAX_INFER_SEC * _SR)   # 超此取**中央窗**判决(clip 级池化标签无需全片)
    _SUBDIR = "beats"
    _WEIGHT = "BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt"
    _REPO = "WeiChihChen/BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2"   # HF 公开仓,自动下载

    def __init__(self, device_id: Optional[int] = None) -> None:
        super().__init__()
        if device_id is not None:
            self.device = f"cuda:{device_id}" if device_id >= 0 else "cpu"

    # ── 加载 ──────────────────────────────────────────────────────────────────
    def _load_impl(self, device_id: Optional[str] = None) -> None:
        import torch
        from speechbrain.lobes.models.beats import BEATs

        wpath = models_dir() / self._SUBDIR / self._WEIGHT
        dev = str(device_id if device_id is not None else self.device)
        # 微调权重的 cfg.finetuned_model=True → BEATs 内建 527 类 predictor,forward 直出 sigmoid 概率。
        # 本地优先:缺/坏则 BEATs/torch.load 抛 → 兜底 fetch_hf 下载后重载。
        model, ck = load_local_first(
            lambda: (BEATs(ckp_path=str(wpath), freeze=True),
                     torch.load(str(wpath), map_location="cpu", weights_only=False)),
            fetch=lambda: fetch_hf(self._REPO, self._WEIGHT, wpath.parent, desc="BEATs 唱歌检测(~350MB)"),
            desc="BEATs 唱歌检测")
        model.to(dev).eval()
        self.model = model
        self._model_source = str(wpath)
        # **按官方 label_dict 建目标类的输出位置索引**(label_dict[idx]=mid → 反查 mid→idx),不用标准 csv 序。
        mid2idx = {mid: idx for idx, mid in ck["label_dict"].items()}
        self._idx = {name: mid2idx[mid] for name, mid in _TARGET_MIDS.items() if mid in mid2idx}
        missing = [n for n in _TARGET_MIDS if n not in self._idx]
        if missing:
            raise RuntimeError(f"BEATs label_dict 缺目标类: {missing}")

    # ── 官方前向(唯一取概率的入口)────────────────────────────────────────────
    def _probs(self, batch: "np.ndarray") -> "np.ndarray":
        """``[B, T]`` 等长波形 → ``[B, 527]`` sigmoid 概率。**只走官方 forward**,不拆内部池化。"""
        import torch
        import numpy as np

        with torch.no_grad():
            x = torch.from_numpy(np.ascontiguousarray(batch, dtype="float32")).to(self.device)
            wav_lens = torch.ones(x.shape[0], device=self.device)   # speechbrain 相对长度(等长窗=满长)
            _feat, lprobs, _mask = self.model(x, wav_lens)          # 官方:池化后 sigmoid 的 527 类概率
        return lprobs.detach().cpu().numpy()

    # ── 推理 ──────────────────────────────────────────────────────────────────
    def _infer_impl(self, input_data: Union[str, Path, "np.ndarray"]) -> dict:
        """一段音频(wav 路径 / 16kHz mono float32 数组)→ ``{speech, singing, choir, rapping, music}``
        官方标签概率。**不判唱说**:抑制、比大小与边界都在管线算法层(见模块文档)。"""
        import librosa
        import numpy as np

        if isinstance(input_data, np.ndarray):
            y = input_data.astype("float32")
        else:
            y, _ = librosa.load(str(input_data), sr=self._SR, mono=True)
            y = y.astype("float32")

        n = int(y.shape[0])
        if n == 0:                        # 空段(不该发生:边界由算法层定)→ 中性默认说话,不误当唱段丢配音
            return {k: (1.0 if k == "speech" else 0.0) for k in _TARGET_MIDS}
        if n > self._MAX_SAMPLES:         # 防御:超长片取**中央窗**(clip 级池化标签无需全片)→ 免 O(L²) OOM
            off = (n - self._MAX_SAMPLES) // 2
            y = y[off: off + self._MAX_SAMPLES]
            n = int(y.shape[0])
        if n < self._MIN_SAMPLES:         # 极短单元:循环平铺到最小长度(保谱内容,全局池化下等价,不像补零稀释)
            y = np.tile(y, -(-self._MIN_SAMPLES // n))[: self._MIN_SAMPLES]

        clip = self._probs(y[None, :])[0]
        return {k: float(clip[i]) for k, i in self._idx.items()}
