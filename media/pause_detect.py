"""静音 / 停顿检测(**全项目唯一实现**;用户 10-05/06 定;算法、常数、验证与被否方案见 ``docs/pause_detect.md``)。

任意音频(音量 / 底噪 / 数字静音 / 采样率 / 长短不限)→ **两路停顿区间**,区间中点 = 切点。调用方不传参数,按领域挑一路:
``Pauses.syllable`` 音节路(说话)/ ``Pauses.phrase`` 乐句路(音乐及其他声音)。**只有常数**(物理推导或论文定值),**没有阈值**。

0. **入口闸门**(物理上无声 → 整段一个静音区间,两路相同):逐 10ms 帧均方功率按 0.1s(人耳响度时间积分)滑动平均,换 dBFS:
   99 分位 < -96.33 dBFS(16 位量化噪声底 = 6.02×16)= 数字静音;响度典型起伏(标准差)< 1dB(人耳响度辨别阈)= 听不出任何变化。
   用标准差不用最大−最小:后者随时长增长(恒定白噪声 60s 就 >1dB),标准差不随时长变;至少两个积分窗(0.2s)才谈得上"变化"。
   "在整体里听不见"(如分轨里的人声分离残留)**不归本模块**——单一输入判断不了掩蔽,由手里有原混音的调用方判断。
1. **强度包络**:Praat 口径(``speech_rate._intensity_db``,64ms Kaiser 窗 / 16ms 步)。
2. **响度刻度** = (帧功率 ÷ 本段 99 分位功率)^0.3——发声侧声强 ∝ 声门下压^3.3(Titze & Sundberg 1992)⇔ 力 ∝ 声强^0.3,
   感知侧响度 ∝ 声强^0.3(Stevens 幂定律)。dB 刻度上帧分布单调无谷,响度刻度上分出层(10-05 实测)。
3. **分层**:响度做一维聚类(每帧归中心最近的一层,迭代到归属不变),两层得"低能量 / 说话"界,三层得最底层(无声层)界。
4. **无声核心** = 三层最底层的每一段连续帧(两层界以下、不在最底层的只是衰减 / 起音 / 弱辅音——10-05 听证:按两层界量时长会把
   "闭了一次嘴"的前后音节衰减 / 起音算进去,当成停顿)。
5. **音节路**:核心时长 ≥ 本人音节周期(相邻音节核间隔中位数)。音节核 = ``speech_rate.analyze`` 论文口径:强度峰高于两层界、
   与前一存活峰之间下探 ≥ 2dB、峰处有基频 50–450Hz。短于一个音节 = 节奏之内的音节间隙,切在这里会切断发音。
6. **乐句路**:核心时长 ≥ 声音事件周期。事件 = 高于无声层的全部强度峰(同样下探 2dB,**不做基频校验**——乐音 / 鼓 / 噪声都算
   "有东西在响");短于事件节奏 = 在响着的东西内部。不找起音、不分音乐还是人声(排除法)。
7. 音节核 / 事件不足两个:对应那一路无从判断节奏,不排除(全部核心输出)。

说话时事件周期(含辅音峰)短于音节周期,音节路 ⊆ 乐句路(故不设交集路,10-06 定)。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

import numpy as np

from .speech_rate import MIN_PITCH, _intensity_db, analyze

QUANT_FLOOR_DB = -6.02 * 16    # 16 位量化噪声底(dBFS,满刻度均方 = 1):99 分位低于它 = 数字静音
JND_DB = 1.0                   # 人耳响度辨别阈:响度典型起伏(标准差)小于它 = 听不出任何变化
INTEGRATION = 0.1              # 人耳响度时间积分(秒,文献 100–200ms):闸门能量按它滑动平均
LOUDNESS_EXP = 0.3             # 响度指数:力 / 响度 ∝ 声强^0.3

Span = tuple[float, float]


@dataclass
class Pauses:
    """两路停顿区间(秒,原轴,升序、互不重叠)。区间中点 = 切点(``cuts``)。"""
    syllable: list[Span]                 # 音节路:说话用
    phrase: list[Span]                   # 乐句路:音乐及其他声音用
    cores: list[Span] = field(default_factory=list)   # 全部无声核心(两路都是它的子集;算"去掉静音后的发音时长"用)
    silent: bool = False                 # 入口闸门判定整段物理上无声(两路都是整段一个区间)
    syllable_period: Optional[float] = None   # 本人音节周期(秒;音节核不足两个为 None)
    event_period: Optional[float] = None      # 声音事件周期(秒;事件不足两个为 None)
    n_nuclei: int = 0                    # 音节核个数
    n_events: int = 0                    # 声音事件个数

    @staticmethod
    def cuts(spans: list[Span]) -> list[float]:
        """停顿区间 → 切点(区间中点)。"""
        return [(a + b) / 2 for a, b in spans]


def _layers(x: np.ndarray, k: int) -> list[float]:
    """一维 k 层聚类:每个值归中心最近的一层,迭代到归属不变;返回 k-1 条层界(升序,= 相邻中心的中点)。"""
    c = np.quantile(x, np.linspace(0, 1, k))
    lab = None
    while True:
        bnd = (c[:-1] + c[1:]) / 2
        new = np.searchsorted(bnd, x)
        if lab is not None and np.array_equal(new, lab):
            return [float(v) for v in bnd]
        lab = new
        c = np.sort(np.array([x[lab == i].mean() if np.any(lab == i) else c[i] for i in range(k)]))


def is_silent(y: np.ndarray, sr: int) -> bool:
    """入口闸门:物理上无声(数字静音 / 恒定底噪 / 恒定音)→ True。只用常数,见模块文档 0。"""
    y = np.asarray(y, dtype=np.float64)
    if y.ndim > 1:
        y = y.mean(axis=1)
    n = max(1, int(round(0.010 * sr)))
    m = len(y) // n
    if m == 0:
        return True
    p = np.mean(np.square(y[:m * n].reshape(m, n)), axis=1)
    k = max(1, int(round(INTEGRATION / 0.010)))
    pm = np.convolve(p, np.ones(k) / k, mode="valid") if m >= k else np.array([p.mean()])
    e = 10.0 * np.log10(pm + 1e-30)
    if np.quantile(e, 0.99) < QUANT_FLOOR_DB:
        return True
    return bool(m >= 2 * k and e.std() < JND_DB)


def _to_db(level: float) -> float:
    """响度刻度上的层界 → 相对 99 分位的 dB(供 ``analyze`` 的峰门槛)。"""
    return 10.0 * np.log10(level) / LOUDNESS_EXP if level > 0 else -np.inf


def detect_pauses(y: np.ndarray, sr: int) -> Pauses:
    """任意音频 → 两路停顿区间(见模块文档)。"""
    y = np.asarray(y, dtype=np.float64)
    if y.ndim > 1:
        y = y.mean(axis=1)
    dur = len(y) / sr
    if is_silent(y, sr):                                                # 0 入口闸门
        return Pauses([(0.0, dur)], [(0.0, dur)], [(0.0, dur)], silent=True)
    db, t = _intensity_db(y, sr)                                        # 1 强度包络
    hop = float(t[1] - t[0]) if t.size > 1 else 0.8 / MIN_PITCH
    loud = 10.0 ** (LOUDNESS_EXP * (db - float(np.quantile(db, 0.99))) / 10.0)   # 2 响度刻度
    two = _layers(loud, 2)[0]                                           # 3 两层界 / 三层最底层界
    floor = _layers(loud, 3)[0]
    nuc = np.asarray(analyze(y, sr, silence_db=_to_db(two)).syllable_times, dtype=float)               # 5 音节核
    ev = np.asarray(analyze(y, sr, silence_db=_to_db(floor), voicing_check=False).syllable_times, dtype=float)   # 6 声音事件
    period = float(np.median(np.diff(nuc))) if nuc.size >= 2 else None
    ev_period = float(np.median(np.diff(ev))) if ev.size >= 2 else None
    syllable: list[Span] = []
    phrase: list[Span] = []
    cores: list[Span] = []
    core, i = loud < floor, 0
    while i < core.size:                                                # 4 无声核心:三层最底层的每一段连续帧
        if not core[i]:
            i += 1
            continue
        j = i
        while j < core.size and core[j]:
            j += 1
        # 帧按步长平铺(中心 ± 半步);首 / 末帧之外的边缘样本只被首 / 末帧的窗分析过 → 归首 / 末帧,核心触边即延到文件边
        a = 0.0 if i == 0 else max(0.0, float(t[i]) - hop / 2)
        b = dur if j == core.size else min(dur, float(t[j - 1]) + hop / 2)
        cores.append((a, b))
        if period is None or b - a >= period:                           # 5 音节路
            syllable.append((a, b))
        if ev_period is None or b - a >= ev_period:                     # 6 乐句路
            phrase.append((a, b))
        i = j
    return Pauses(syllable, phrase, cores, False, period, ev_period, int(nuc.size), int(ev.size))


def detect_pauses_file(path: Union[str, Path]) -> Pauses:
    """读音频文件(多声道取均值)→ ``detect_pauses``。"""
    import soundfile as sf

    y, sr = sf.read(str(path), dtype="float64", always_2d=False)
    return detect_pauses(y, sr)
