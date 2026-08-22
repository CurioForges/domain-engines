"""SingingDetectEngine: 逐语音单元判「唱歌 / 说话」(PANNs Cnn14,AudioSet 音频打标)。

**判据(实测定,见 tmp 频谱/漏轨分析)**:输入必须是 **VAD 有声段**(已保证是人声)。PANNs 的
"Singing" 类在孤立人声上激活不足、不用;改用 **speech(说话式发声)+ music(唱腔和声性)两维**
判决(见 ``_infer_impl`` 与阈值常量):真歌 speech≈0.20–0.24/music≈0.20–0.44,主播解说
speech≈0.53–0.63/music≈0.02,中间带(激昂说话 vs 轻伴奏真唱)由 music 裁决。

关键实测:真歌的 Demucs vocals 轨**零乐器漏轨**(次低频 0%、唱句间隙死静、与 bass/drums/other
分轨负相关)却仍高 music → **music 分来自唱腔本身**(持续音高/和声性),非伴奏残留,故是稳定的
内在维度、清唱同样触发。输入用**分离后的 vocals 轨**(补伴奏上下文经测无增益,反引入干扰)。

- 直接实例化 Cnn14(**不走 panns_inference.AudioTagging** —— 它内部 DataParallel 吃所有卡,
  多卡 NCCL 崩;这里钉单卡)。权重:``checkpoints/panns/Cnn14_mAP=0.431.pth``(~320MB,zenodo)。
- 轻模型(~80M 参数):``SUBPROCESS_INFER=False``,载一次进程内批量分类,免 spawn 开销。
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import numpy as np

from ... import logger
from ..base import BaseModel, models_dir

# AudioSet 527 类固定序:Speech=0 / Singing=27 / Choir=28 / Rapping=36 / Music=137。
_IDX = {"speech": 0, "singing": 27, "choir": 28, "rapping": 36, "music": 137}


class SingingDetectEngine(BaseModel[dict]):
    """PANNs Cnn14 唱/说判别(VAD 有声段 → speech 分阈值)。仅管线上下文可用(重推理闸)。"""

    HEAVY_INFERENCE = True     # 载权重上 GPU:base 闸 + 纪律测试对拍,仅 task 管线可用
    VRAM_GB = 0.6              # Cnn14 单实例峰值(小)
    SUBPROCESS_INFER = False   # 轻模型:进程内载一次、逐单元批量分类,免子进程 spawn 开销

    # 唱/说 2D 判决(speech=说话式发声,music=唱腔和声性;实测两维近独立):
    #   speech <  SPEECH_SING          → 唱(非说话式发声,含清唱)
    #   speech >= SPEECH_SPEAK         → 说(强说话式,叠音乐也是说话,要配音)
    #   SPEECH_SING ≤ speech < SPEAK   → 中间带,由 music 裁决:music>MUSIC_MIN → 唱,否则说
    # 标定(见 tmp 频谱/漏轨分析):真歌 speech≈0.20–0.24、music≈0.20–0.44;主播解说 speech≈0.53–0.63、
    # music≈0.02。且真歌 vocals 轨**零乐器漏轨**(次低频 0%、间隙死静、与乐器分轨负相关)却高 music →
    # music 来自**唱腔本身**(持续音高/和声性),非伴奏残留,故可作中间带的独立裁决维;清唱同样抬 music。
    # 方向保守(宁可漏判唱→多配音,不漏配解说);说唱=读歌词 speech 高→判说话去配音是**正确**的。
    SPEECH_SING = 0.45        # speech 低于此:铁定唱
    SPEECH_SPEAK = 0.60       # speech 高于此:铁定说
    MUSIC_MIN = 0.12          # 中间带唱腔和声性下限(真歌 0.20+ 过、说话 0.02 不过)
    _SR = 32000               # PANNs 采样率
    # Cnn14 经多层 2× 下采样(mel 帧 →conv/pool ×5),输入过短会让特征图时间维塌成 0 → avg_pool2d
    # 崩(RuntimeError: Output size is too small)。极短话语单元循环平铺到此长度再喂(1s 帧数充裕)。
    _MIN_SAMPLES = _SR        # 最小安全输入长度(1 秒)
    _SUBDIR = "panns"
    _WEIGHT = "Cnn14_mAP=0.431.pth"
    _WEIGHT_URL = "https://zenodo.org/record/3987831/files/Cnn14_mAP%3D0.431.pth?download=1"

    def __init__(self, device_id: Optional[int] = None) -> None:
        super().__init__()
        if device_id is not None:
            self.device = f"cuda:{device_id}" if device_id >= 0 else "cpu"

    # ── 加载 ──────────────────────────────────────────────────────────────────
    def _load_impl(self, device_id: Optional[str] = None) -> None:
        import torch
        from panns_inference.models import Cnn14

        wpath = models_dir() / self._SUBDIR / self._WEIGHT
        if not wpath.exists():
            raise FileNotFoundError(
                f"PANNs Cnn14 权重缺失: {wpath}\n"
                f"下载(~320MB,zenodo):\n"
                f"  mkdir -p {wpath.parent}\n"
                f"  curl -L '{self._WEIGHT_URL}' -o '{wpath}'")

        dev = str(device_id if device_id is not None else self.device)
        # AudioTagging 的标准 Cnn14 构造参数(与 checkpoint 对齐);不用其 DataParallel 封装。
        model = Cnn14(sample_rate=self._SR, window_size=1024, hop_size=320,
                      mel_bins=64, fmin=50, fmax=14000, classes_num=527)
        ckpt = torch.load(str(wpath), map_location=dev)
        model.load_state_dict(ckpt["model"])
        model.to(dev).eval()
        self.model = model
        self._model_source = str(wpath)

    # ── 推理 ──────────────────────────────────────────────────────────────────
    def _infer_impl(self, input_data: Union[str, Path, np.ndarray]) -> dict:
        """一个 **VAD 有声段**(wav 路径 / 32kHz mono float32 数组)→ 判别结果 dict:
        ``{is_singing: bool, speech: float, singing: float, music: float}``。"""
        import librosa
        import torch

        if isinstance(input_data, np.ndarray):
            y = input_data.astype("float32")
        else:
            y, _ = librosa.load(str(input_data), sr=self._SR, mono=True)
            y = y.astype("float32")

        n = int(y.shape[0])
        if n == 0:                        # 空段(不该发生:输入是 VAD 有声段)→ 中性默认判说话,不误当唱段丢配音
            return {k: (1.0 if k == "speech" else 0.0) for k in _IDX} | {"is_singing": False}
        if n < self._MIN_SAMPLES:         # 极短单元:循环平铺到最小长度(保谱内容,clipwise 全局池化下等价,不像补零稀释 speech 分)
            y = np.tile(y, -(-self._MIN_SAMPLES // n))[: self._MIN_SAMPLES]

        with torch.no_grad():
            x = torch.from_numpy(y[None, :]).to(self.device)
            out = self.model(x, None)
            clip = out["clipwise_output"][0].detach().cpu().numpy()

        sc = {k: float(clip[i]) for k, i in _IDX.items()}
        sp, mu = sc["speech"], sc["music"]
        if sp < self.SPEECH_SING:            # 非说话式发声 → 唱(含清唱)
            sing = True
        elif sp >= self.SPEECH_SPEAK:        # 强说话式 → 说(叠音乐也配音)
            sing = False
        else:                                # 中间带:唱腔和声性(music)裁决
            sing = mu > self.MUSIC_MIN
        sc["is_singing"] = sing
        return sc
