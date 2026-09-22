"""SingingDetectEngine: 唱/说判别(**BEATs iter3+**,AudioSet 音频打标,SOTA 级 mAP≈0.5)。

两种模式,**概率一律经官方接口 ``self.model(wav, wav_lens)`` 取得**:

1. **整段判别**(默认):一个 VAD 有声段 → ``{is_singing, speech, singing, choir, rapping, music}``。
   判据为按决断力排序的优先级阈值级联(见下方阈值常量)。S02 现用此模式。
2. **逐段扫描**(``framewise=True``):整轨 → 等长窗**滑窗**逐窗调官方接口 → 每窗一组标签概率(曲线)
   + 按滞回切出的唱段区间。**分辨率 = 步长**(默认 0.5s),不是 BEATs 内部 patch 的 0.16s。

⚠ **为什么用滑窗而不是拆池化层**:官方微调头对 patch 维求 logits 均值后才 sigmoid,只有池化后的值
受过训练监督;逐 patch 的 sigmoid 是未校准的内部量。且实测**节奏类标签依赖窗内上下文**——同一段
说唱,官方整段输出 rapping=0.40,而按 patch 拆开后逐帧只有 0.0005。滑窗每一窗都是完整的官方前向,
数值与整段模式同尺度、可直接比阈值。
⚠ **切勿手搓前向**:``preprocess(source, fbank_mean=15.41663, fbank_std=6.55582)`` 的第二个位置参数是
**fbank_mean 而非 wav_lens**(与 ``forward(wav, wav_lens, ...)`` 不同),误传会把归一化均值从 15.4 换成 1.0,
特征整体平移、所有标签概率失真(曾据此得出"rapping 全片为 0"的错误结论)。

- 走 **speechbrain 的 BEATs 实现**(``speechbrain.lobes.models.beats.BEATs``,已随 speechbrain 装):载
  AudioSet-**微调**权重(cfg.finetuned_model=True → 内建 527 类 predictor 头),forward 直出 sigmoid 527 类概率。
  权重:``checkpoints/beats/BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt``(~350MB,HF: WeiChihChen/…)。
- GPU 重引擎(HEAVY_INFERENCE=True):批量走 ``map_concurrent``(每卡独立子进程);单次推理默认也走子进程。
  **输入须封顶**:BEATs 自注意力 O(L²),超长片直送爆内存(见 ``_MAX_INFER_SEC``);逐段扫描模式天然分窗,不受此限。
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import numpy as np

from atelier_core.core import logger
from ..base import BaseModel, fetch_hf, load_local_first, models_dir

# 目标类的 AudioSet mid(machine id)。**BEATs 微调头的输出顺序按 checkpoint['label_dict']**(官方文档:
# label_dict[输出idx]=mid),**不是**标准 csv 的 0/27/137 序——故运行时从 label_dict 反查真实输出位置。
_TARGET_MIDS = {"speech": "/m/09x0r", "singing": "/m/015lz1", "choir": "/m/0l14jd",
                "rapping": "/m/06bxc", "music": "/m/04rlf"}


class SingingDetectEngine(BaseModel[dict]):
    """BEATs iter3+ 唱/说判别:整段判别(S02 用)+ 逐段扫描出唱段区间。仅管线上下文可用(重推理闸)。"""

    HEAVY_INFERENCE = True     # 载权重上 GPU:base 闸 + 纪律测试对拍,仅 task 管线可用
    VRAM_GB = 1.5              # BEATs 单实例峰值

    # ── 整段判别的阈值级联(**按决断力排序**,非"谁大用谁"对称竞争——后者实测只 94%)────────
    #   ① rapping >  RAP_SING          → 唱(说唱:归唱段直通不配音;独立优先门,**不与 speech 比大小**)
    #   ② speech  <  SPEECH_SING       → 唱(非说话式发声,含清唱)
    #   ③ speech  >= SPEECH_SPEAK      → 说(强说话式,叠音乐也配音)
    #   ④ 中间带                        → music>MUSIC_MIN → 唱,否则说
    # 100 样本人工真值实测本级联 100%(94/94)。⚠ 阈值**全局固定**,不随创作者音色/唱腔自适应,存在边界
    # 漂移风险(见 memory project_singing_detect_threshold)。
    RAP_SING = 0.15           # rapping 高于此:判说唱→唱段直通(实测真唱/真说 rapping ≤0.016,说唱段 0.40)
    SPEECH_SING = 0.25        # speech 低于此:铁定唱(真唱 ~0.02 稳过;说话最低 ~0.43 不会误入)
    SPEECH_SPEAK = 0.60       # speech 高于此:铁定说
    MUSIC_MIN = 0.25          # 中间带唱腔和声性下限(真唱 music~0.30 过;说话 music≤0.12 不过)

    # ── 逐段扫描(framewise)────────────────────────────────────────────────────
    _WIN_SEC = 3.0            # 扫描窗长(秒):须 ≥1s(BEATs 最小安全长度),且足够让节奏类标签成立
                              #   (实测 rapping 需窗内上下文,过短即认不出说唱)
    _HOP_SEC = 1.0            # 扫描步长(秒)= 曲线分辨率。**边界精度不受此限**:切出的区间边界再经
                              #   能量谷底吸附(见 _snap_spans)微调到真实静音处
    _SCAN_BATCH = 64          # 每批窗数(等长窗可批;批越大越快,受显存约束)
    # 能量谷底吸附:扫描步长决定的边界只能落在网格上,实际唱段起止在音乐/说话的**能量低谷**处。
    # 故每个边界在 ±_HOP_SEC 内找短时能量最低点并移过去——粗扫定位、能量对齐,兼顾速度与精度。
    _SNAP_FRAME = 0.025       # 吸附用短时能量:窗长(秒)
    _SNAP_HOP = 0.005         # 吸附用短时能量:跳距(秒)= 吸附后的边界分辨率
    # 区间切分:对 music−speech 做滞回(严进宽出),避免一段音乐被中间低谷切碎、也避免说话区零星触发。
    _EXIT_DELTA = 0.20        # 延伸阈值 = 进入阈值 − 此值(滞回带宽)
    _MIN_SPAN = 1.0           # 最短唱段(秒):短于此的判定丢弃

    # ── 本片自校准:VAD 高置信说话区 → 说话基准 → 推出进入阈值 ────────────────────
    # silero VAD 是**说话**检测器,对唱腔几乎不响应(实测唱段 0.06~0.14、说话 0.93~1.00),故可用它
    # 圈出"确定是说话"的区段作参考,再以该片自己的说话特征定阈值——跨片基线差异由此吸收
    # (实测四片说话基准 −0.63~−0.70,跨度仅 0.07;而固定阈值需 −0.22~−0.63,跨度 0.4)。
    _VAD_REF_MIN = 0.90       # 参考区入选:silero 人声概率 ≥ 此(实测污染率 0~6.4%)
    _VAD_WIN = 512            # silero 单帧样本数(16k 下约 32ms),官方固定值
    _REF_MIN_SEC = 20.0       # 参考区总时长下限:不足则无法自校准 → 退回 _FALLBACK_ENTER
    _FALLBACK_ENTER = 0.30    # 无足够参考区时的兜底进入阈值(看样本定的初值,未经标定)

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

        with torch.no_grad():
            x = torch.from_numpy(np.ascontiguousarray(batch, dtype="float32")).to(self.device)
            wav_lens = torch.ones(x.shape[0], device=self.device)   # speechbrain 相对长度(等长窗=满长)
            _feat, lprobs, _mask = self.model(x, wav_lens)          # 官方:池化后 sigmoid 的 527 类概率
        return lprobs.detach().cpu().numpy()

    def _judge(self, sc: dict) -> bool:
        """整段级联判决(见类常量注释)。"""
        sp, mu, rp = sc["speech"], sc["music"], sc["rapping"]
        if rp > self.RAP_SING:               # 说唱:rapping 高 → 唱段直通(优先门,不与 speech 比大小)
            return True
        if sp < self.SPEECH_SING:            # 非说话式发声 → 唱(含清唱)
            return True
        if sp >= self.SPEECH_SPEAK:          # 强说话式 → 说(叠音乐也配音)
            return False
        return mu > self.MUSIC_MIN           # 中间带:唱腔和声性(music)裁决

    # ── 推理 ──────────────────────────────────────────────────────────────────
    def _infer_impl(self, input_data: Union[str, Path, "np.ndarray"],
                    framewise: bool = False,
                    threshold: Optional[float] = None,
                    min_span: Optional[float] = None) -> dict:
        """整段判别(默认)或逐段扫描(``framewise=True``)。

        整段:一个 **VAD 有声段**(wav 路径 / 16kHz mono float32 数组)→
        ``{is_singing: bool, speech/singing/choir/rapping/music: float}``。

        逐段扫描:整轨 → ``{step: 秒/点, window: 窗长秒, speech/music/singing/rapping/choir: [float],
        spans: [[起, 止], …], spans_raw: [[起, 止], …], ref: {…}}``。阈值由**本片自校准**得出
        (VAD 高置信说话区 → 说话基准 → ``_threshold``;``threshold=`` 可直接覆盖,``min_span`` 同理);
        ``spans`` 经能量谷底吸附,``spans_raw`` 是吸附前的网格边界;``ref`` 是参考区统计(基准/离散度/
        分位数/各标签均值)与最终阈值,供阈值公式研究与诊断。曲线一并返回,调用方可自行改判据重切。
        """
        import librosa

        if isinstance(input_data, np.ndarray):
            y = input_data.astype("float32")
        else:
            y, _ = librosa.load(str(input_data), sr=self._SR, mono=True)
            y = y.astype("float32")

        if framewise:
            return self._scan(y, threshold, min_span)

        n = int(y.shape[0])
        if n == 0:                        # 空段(不该发生:输入是 VAD 有声段)→ 中性默认判说话,不误当唱段丢配音
            return {k: (1.0 if k == "speech" else 0.0) for k in _TARGET_MIDS} | {"is_singing": False}
        if n > self._MAX_SAMPLES:         # 防御:超长片取**中央窗**(clip 级池化标签无需全片)→ 免 O(L²) OOM
            off = (n - self._MAX_SAMPLES) // 2
            y = y[off: off + self._MAX_SAMPLES]
            n = int(y.shape[0])
        if n < self._MIN_SAMPLES:         # 极短单元:循环平铺到最小长度(保谱内容,全局池化下等价,不像补零稀释)
            y = np.tile(y, -(-self._MIN_SAMPLES // n))[: self._MIN_SAMPLES]

        clip = self._probs(y[None, :])[0]
        sc = {k: float(clip[i]) for k, i in self._idx.items()}
        sc["is_singing"] = self._judge(sc)
        return sc

    def _vad_probs(self, y: "np.ndarray", step: float, n: int) -> "np.ndarray":
        """整轨 silero 人声概率,重采样到扫描网格(每点一个概率)。

        silero 为有状态 RNN:整轨**顺序**喂入(只 reset 一次),按 ``_VAD_WIN`` 逐帧取概率,再按扫描步长
        取每个窗内的均值。不复用 ``vad.speech_prob_means``:那个按区间逐段 reset 且只接文件路径,
        本引擎拿到的是数组、且需整轨连续概率。
        """
        from silero_vad import load_silero_vad

        import torch

        model = load_silero_vad()
        model.reset_states()
        win = self._VAD_WIN
        nfr = max(1, (len(y) - win) // win + 1)
        probs = np.zeros(nfr, dtype="float32")
        with torch.no_grad():
            for i in range(nfr):
                chunk = torch.from_numpy(y[i * win:(i + 1) * win])
                if chunk.shape[0] < win:
                    break
                probs[i] = float(model(chunk, self._SR).item())
        fr_per = max(1, int(round(step * self._SR / win)))        # 每个扫描点覆盖的 silero 帧数
        out = np.zeros(n, dtype="float32")
        for k in range(n):
            a = min(nfr, k * fr_per)
            b = min(nfr, a + fr_per)
            out[k] = probs[a:b].mean() if b > a else (probs[-1] if nfr else 0.0)
        return out

    def _threshold(self, ref: dict) -> float:
        """由本片说话基准推出唱段**进入阈值**。

        ⚠ **公式待定**:此处为占位实现(基准 + 固定偏移),尚未在多样本上标定。``ref`` 提供了
        参考区的完整统计(见 ``_scan`` 的 ``ref`` 返回块:中位/均值/MAD/分位数/各标签均值),
        待选定公式后只改本方法,其余流程不变;调用方也可直接传 ``threshold=`` 覆盖。
        """
        return float(ref["score_median"]) + 0.50        # ← 占位:待研究后替换

    def _snap_spans(self, y: "np.ndarray", spans: list, ml: float) -> int:
        """边界谷底吸附(就地改 ``spans``):每个边界在 ±``_HOP_SEC`` 内移到**短时能量最低点**。

        扫描步长决定的边界只落在网格上,真实起止在能量低谷(唱段前后的换气/停顿)。只在边界邻域切片
        算能量(整轨算一遍内存吃不消);吸附后仍保证:不越界、不与邻段交叉、段长不短于 ``ml``。
        返回实际移动的边界数。
        """
        w, h = int(self._SNAP_FRAME * self._SR), int(self._SNAP_HOP * self._SR)
        rad = int(self._HOP_SEC * self._SR)
        dur = y.shape[0] / self._SR
        moved = 0

        def trough(t: float, lo: float, hi: float) -> float:
            """在 [t−hop, t+hop] ∩ [lo, hi] 内找能量最低点的时刻;帧数不足则原样返回。"""
            a = max(int(lo * self._SR), int(t * self._SR) - rad)
            b = min(int(hi * self._SR), int(t * self._SR) + rad)
            if b - a < w + h:
                return t
            seg = y[a:b].astype("float64")
            n = (len(seg) - w) // h + 1
            idx = np.arange(w)[None, :] + h * np.arange(n)[:, None]
            rms = (seg[idx] ** 2).mean(axis=1)
            return (a + int(np.argmin(rms)) * h + w / 2) / self._SR

        for i, sp in enumerate(spans):
            lo = spans[i - 1][1] if i else 0.0             # 不越到前一段里
            hi = spans[i + 1][0] if i + 1 < len(spans) else dur
            s = trough(sp[0], lo, min(sp[1], hi))
            e = trough(sp[1], max(s, lo), hi)
            if e - s >= ml:                                 # 吸附不得把段缩到短于下限
                moved += (abs(s - sp[0]) > 1e-3) + (abs(e - sp[1]) > 1e-3)
                sp[0], sp[1] = round(s, 3), round(e, 3)
        return moved

    def _scan(self, y: "np.ndarray", threshold: Optional[float],
              min_span: Optional[float]) -> dict:
        """整轨扫描,四步:①VAD 圈高置信说话区 ②在参考区取说话基准 ③推出阈值 ④全轨滞回切段。

        分辨率 = ``_HOP_SEC``,边界再经能量谷底吸附。阈值由本片自校准得出(见 ``_threshold``),
        ``threshold`` 给定则直接用它、跳过①②③。
        """
        ml = self._MIN_SPAN if min_span is None else float(min_span)

        nwin, nhop = int(self._WIN_SEC * self._SR), int(self._HOP_SEC * self._SR)
        total = int(y.shape[0])
        if total < nwin:                                  # 整轨短于一窗:循环平铺,当单窗处理
            y = np.tile(y, -(-nwin // max(1, total)))[:nwin]
            total = nwin
        starts = list(range(0, total - nwin + 1, nhop))
        if starts[-1] != total - nwin:                    # 末窗对齐音轨尾部,不留空洞
            starts.append(total - nwin)

        probs = np.empty((len(starts), 527), dtype="float32")
        for i in range(0, len(starts), self._SCAN_BATCH):
            chunk = starts[i: i + self._SCAN_BATCH]
            probs[i: i + len(chunk)] = self._probs(np.stack([y[s: s + nwin] for s in chunk]))

        curves = {k: probs[:, i].astype("float64") for k, i in self._idx.items()}
        centers = np.array([s / self._SR + self._WIN_SEC / 2 for s in starts])
        score = curves["music"] - curves["speech"]

        # ①② VAD 圈高置信说话区 → 本片说话基准(参考区统计一并返回,供阈值公式研究)
        ref: dict = {"vad_min": self._VAD_REF_MIN, "frames": 0, "seconds": 0.0, "calibrated": False}
        if threshold is None:
            vad = self._vad_probs(y, self._HOP_SEC, len(score))
            sel = vad >= self._VAD_REF_MIN
            ref["frames"] = int(sel.sum())
            ref["seconds"] = round(float(sel.sum() * self._HOP_SEC), 1)
            if ref["seconds"] >= self._REF_MIN_SEC:
                s_ref = score[sel]
                med = float(np.median(s_ref))
                ref.update(calibrated=True,
                           score_median=med, score_mean=float(s_ref.mean()),
                           score_mad=float(np.median(np.abs(s_ref - med))),
                           score_std=float(s_ref.std()),
                           score_p90=float(np.percentile(s_ref, 90)),
                           score_p99=float(np.percentile(s_ref, 99)),
                           score_max=float(s_ref.max()),
                           labels={k: float(v[sel].mean()) for k, v in curves.items()})

        # ③ 推出进入阈值(公式见 _threshold,待标定);滞回带宽固定 _EXIT_DELTA
        if threshold is not None:
            ent = float(threshold)
        elif ref["calibrated"]:
            ent = self._threshold(ref)
        else:
            ent = self._FALLBACK_ENTER
            logger.warning("BEATs 自校准参考区不足(%.1fs < %.1fs)→ 退回兜底阈值 %.2f",
                           ref["seconds"], self._REF_MIN_SEC, ent,
                           layer="ENGINES", component="SingingDetect")
        ext = ent - self._EXIT_DELTA
        ref["enter"], ref["exit"] = round(ent, 4), round(ext, 4)

        # ④ 滞回:严进(≥ent)开段,宽出(≥ext)延伸
        spans: list[list[float]] = []
        i, n = 0, len(score)
        while i < n:
            if score[i] >= ent:
                a = i
                while a > 0 and score[a - 1] >= ext:
                    a -= 1
                b = i
                while b + 1 < n and score[b + 1] >= ext:
                    b += 1
                s = max(0.0, centers[a] - self._HOP_SEC / 2)
                e = min(total / self._SR, centers[b] + self._HOP_SEC / 2)
                if e - s >= ml:
                    if spans and s <= spans[-1][1] + 1e-6:
                        spans[-1][1] = max(spans[-1][1], e)
                    else:
                        spans.append([round(s, 3), round(e, 3)])
                i = b + 1
            else:
                i += 1

        raw = [list(s) for s in spans]                    # 吸附前的网格边界(诊断用,一并返回)
        moved = self._snap_spans(y, spans, ml)            # 边界谷底吸附:粗扫定位 → 能量对齐
        logger.info("BEATs 逐段扫描:%.1fs → %d 窗(窗 %.1fs/步 %.1fs);参考区 %.0fs%s,阈值 %.3f/%.3f;"
                    "唱段 %d 段 %.1fs;边界吸附 %d 处",
                    total / self._SR, len(starts), self._WIN_SEC, self._HOP_SEC, ref["seconds"],
                    ("(基准 %.3f)" % ref["score_median"]) if ref["calibrated"] else "(不足,用兜底)",
                    ent, ext, len(spans), sum(b - a for a, b in spans), moved,
                    layer="ENGINES", component="SingingDetect")
        return {"step": self._HOP_SEC, "window": self._WIN_SEC, "ref": ref,
                "spans": [[float(a), float(b)] for a, b in spans],
                "spans_raw": [[float(a), float(b)] for a, b in raw],   # 吸附前,便于核对吸附效果
                **{k: [round(float(x), 4) for x in v] for k, v in curves.items()}}
