"""SingingDetectEngine: 逐语音单元判「唱歌 / 说话」(**BEATs iter3+**,AudioSet 音频打标,SOTA 级 mAP≈0.5)。

**判据(2D,与 PANNs 版一致的口径,阈值按 BEATs 输出重标定)**:输入必须是 **VAD 有声段**(已保证人声)。
用 **speech(说话式发声)+ music(唱腔和声性)两维** 判决(见 ``_infer_impl`` 与阈值常量):真歌 speech 低、
music 高;主播解说 speech 高、music 近零;中间带由 music 裁决。BEATs 比 PANNs Cnn14(mAP 0.431)整体高一档
(≈0.5),speech/singing 两类都更准。输入用**分离后的 vocals 轨**。

- 走 **speechbrain 的 BEATs 实现**(``speechbrain.lobes.models.beats.BEATs``,已随 speechbrain 装):载
  AudioSet-**微调**权重(cfg.finetuned_model=True → 内建 527 类 predictor 头),forward 直出 sigmoid 527 类概率
  (等价 PANNs 的 clipwise_output)。权重:``checkpoints/beats/BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt``
  (~350MB,HF: WeiChihChen/…)。
- 轻模型(~90M 参数):``SUBPROCESS_INFER=False``,载一次进程内批量分类,免 spawn 开销。
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import numpy as np

from ... import logger
from ..base import BaseModel, models_dir

# 目标类的 AudioSet mid(machine id)。**BEATs 微调头的输出顺序按 checkpoint['label_dict']**(官方文档:
# label_dict[输出idx]=mid),**不是**标准 csv 的 0/27/137 序——故运行时从 label_dict 反查真实输出位置。
_TARGET_MIDS = {"speech": "/m/09x0r", "singing": "/m/015lz1", "choir": "/m/0l14jd",
                "rapping": "/m/06bxc", "music": "/m/04rlf"}


class SingingDetectEngine(BaseModel[dict]):
    """BEATs iter3+ 唱/说判别(VAD 有声段 → 2D speech/music 判决)。仅管线上下文可用(重推理闸)。"""

    HEAVY_INFERENCE = True     # 载权重上 GPU:base 闸 + 纪律测试对拍,仅 task 管线可用
    VRAM_GB = 1.5              # BEATs 单实例峰值
    SUBPROCESS_INFER = False   # 轻模型:进程内载一次、逐单元批量分类,免子进程 spawn 开销

    # 唱/说 2D 判决(speech=说话式发声,music=唱腔和声性):
    #   speech <  SPEECH_SING          → 唱(非说话式发声,含清唱)
    #   speech >= SPEECH_SPEAK         → 说(强说话式,叠音乐也是说话,要配音)
    #   SPEECH_SING ≤ speech < SPEAK   → 中间带,由 music 裁决:music>MUSIC_MIN → 唱,否则说
    # 阈值按 BEATs 两样本实测标定:**真唱 speech≈0.006–0.021、music≈0.30**;**说话 speech≈0.43–0.96、
    # music≤0.12**(不同视频说话 speech 会低到 0.43,故"铁定唱"门须压到 0.25 以下,免把说话误判唱;中间带
    # 只有 music≥0.25 这种唱腔级和声性才判唱)。方向保守:宁可漏判唱→多配音,不把解说误判成唱。
    SPEECH_SING = 0.25        # speech 低于此:铁定唱(真唱 ~0.02 稳过;说话最低 ~0.43 不会误入)
    SPEECH_SPEAK = 0.60       # speech 高于此:铁定说
    MUSIC_MIN = 0.25          # 中间带唱腔和声性下限(真唱 music~0.30 过;说话 music≤0.12 不过)
    _SR = 16000               # BEATs fbank 采样率
    _MIN_SAMPLES = _SR        # 最小安全输入长度(1 秒):极短单元循环平铺到此,免 patch 帧数不足
    _SUBDIR = "beats"
    _WEIGHT = "BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt"
    _WEIGHT_URL = ("https://huggingface.co/WeiChihChen/BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2"
                   "/resolve/main/BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt")

    def __init__(self, device_id: Optional[int] = None) -> None:
        super().__init__()
        if device_id is not None:
            self.device = f"cuda:{device_id}" if device_id >= 0 else "cpu"

    # ── 加载 ──────────────────────────────────────────────────────────────────
    def _load_impl(self, device_id: Optional[str] = None) -> None:
        import torch
        from speechbrain.lobes.models.beats import BEATs

        wpath = models_dir() / self._SUBDIR / self._WEIGHT
        if not wpath.exists():
            raise FileNotFoundError(
                f"BEATs 权重缺失: {wpath}\n"
                f"下载(~350MB,HuggingFace):\n"
                f"  mkdir -p {wpath.parent}\n"
                f"  curl -L '{self._WEIGHT_URL}' -o '{wpath}'")

        dev = str(device_id if device_id is not None else self.device)
        # 微调权重的 cfg.finetuned_model=True → BEATs 内建 527 类 predictor,forward 直出 sigmoid 概率。
        model = BEATs(ckp_path=str(wpath), freeze=True)
        model.to(dev).eval()
        self.model = model
        self._model_source = str(wpath)
        # **按官方 label_dict 建目标类的输出位置索引**(label_dict[idx]=mid → 反查 mid→idx),不用标准 csv 序。
        ck = torch.load(str(wpath), map_location="cpu", weights_only=False)
        mid2idx = {mid: idx for idx, mid in ck["label_dict"].items()}
        self._idx = {name: mid2idx[mid] for name, mid in _TARGET_MIDS.items() if mid in mid2idx}
        missing = [n for n in _TARGET_MIDS if n not in self._idx]
        if missing:
            raise RuntimeError(f"BEATs label_dict 缺目标类: {missing}")

    # ── 推理 ──────────────────────────────────────────────────────────────────
    def _infer_impl(self, input_data: Union[str, Path, np.ndarray]) -> dict:
        """一个 **VAD 有声段**(wav 路径 / 16kHz mono float32 数组)→ 判别结果 dict:
        ``{is_singing: bool, speech: float, singing: float, choir: float, rapping: float, music: float}``。"""
        import librosa
        import torch

        if isinstance(input_data, np.ndarray):
            y = input_data.astype("float32")
        else:
            y, _ = librosa.load(str(input_data), sr=self._SR, mono=True)
            y = y.astype("float32")

        n = int(y.shape[0])
        if n == 0:                        # 空段(不该发生:输入是 VAD 有声段)→ 中性默认判说话,不误当唱段丢配音
            return {k: (1.0 if k == "speech" else 0.0) for k in _TARGET_MIDS} | {"is_singing": False}
        if n < self._MIN_SAMPLES:         # 极短单元:循环平铺到最小长度(保谱内容,全局池化下等价,不像补零稀释)
            y = np.tile(y, -(-self._MIN_SAMPLES // n))[: self._MIN_SAMPLES]

        with torch.no_grad():
            x = torch.from_numpy(y[None, :]).to(self.device)
            wav_lens = torch.ones(1, device=self.device)      # speechbrain 相对长度(单段=满长)
            _feat, lprobs, _mask = self.model(x, wav_lens)    # 微调头返回 (特征, sigmoid 527 概率, mask)
            clip = lprobs[0].detach().cpu().numpy()

        sc = {k: float(clip[i]) for k, i in self._idx.items()}
        sp, mu = sc["speech"], sc["music"]
        if sp < self.SPEECH_SING:            # 非说话式发声 → 唱(含清唱)
            sing = True
        elif sp >= self.SPEECH_SPEAK:        # 强说话式 → 说(叠音乐也配音)
            sing = False
        else:                                # 中间带:唱腔和声性(music)裁决
            sing = mu > self.MUSIC_MIN
        sc["is_singing"] = sing
        return sc
