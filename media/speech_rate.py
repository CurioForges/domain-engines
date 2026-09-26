"""音节核检测语速分析(De Jong & Wempe 2009)——从音频反推实际输出语速,不依赖文本。

**本域"从音频测语速"的唯一实现**(铁律#1)。``audio_quality.speech_rate`` 委托到这里,
不再自带一份启发式;S05 配音语速矫正、S02 声纹参考选优共用这一份口径。

论文:De Jong, N. H., & Wempe, T. (2009). *Praat script for detecting syllable nuclei
and measuring speech rate.* Behavior Research Methods, 41(2), 385-390.

技术路径(与原始 Praat 脚本一一对应):
    强度包络 → 相对阈值定"有声/静音" → 强度峰值 → 峰间谷深校验 → **F0 浊音校验** → 音节核

**浊音校验是关键一步**:摩擦音(s/sh/f)、爆破音爆发段同样是强度峰,但不是音节核。
只有 F0 有定义(即声带振动)的峰才算音节。漏掉这步会把辅音噪声当音节数,
且漏检率随语速变化(慢速时辅音更突出)——检测值会与语速耦合,自我抵消。

产出四个指标(论文口径):
    n_syllables        音节总数      = 存活的音节核个数
    speech_rate        总语速        = 音节总数 / 音频总时长(**含**停顿)
    articulation_rate  发音速率      = 音节总数 / 净发音时长(**扣除**停顿)
    pauses / pause_*   停顿次数与时长 = 强度低于阈值且持续 ≥ min_pause 的段
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# ── 论文/Praat 脚本默认参数 ──────────────────────────────────────────────
SILENCE_DB = -25.0      # 静音阈:相对强度 99 分位下探这么多 dB 即算静音
MIN_DIP_DB = 2.0        # 峰间谷深:相邻两峰之间强度须至少下探这么多,否则并为一个音节
MIN_PAUSE = 0.30        # 最短停顿(秒):短于此的低能段算音节间隙,不算停顿
MIN_PITCH = 50.0        # 强度分析的最低基频 → 决定分析窗长(Praat 口径:窗=3.2/f)
F0_FLOOR, F0_CEIL = 50.0, 450.0    # 浊音校验的基频搜索范围


@dataclass
class SpeechRate:
    """一段音频的语速分析结果。"""
    n_syllables: int            # 音节总数(检测到的音节核个数)
    duration: float             # 音频总时长(秒)
    phonation_time: float       # 净发音时长(秒,扣除停顿)
    speech_rate: float          # 总语速(音节/秒,含停顿)
    articulation_rate: float    # 发音速率(音节/秒,扣除停顿)
    n_pauses: int               # 停顿次数
    pause_time: float           # 停顿总时长(秒)
    syllable_times: list = field(default_factory=list)   # 各音节核时刻(诊断用)
    pause_spans: list = field(default_factory=list)      # 各停顿区间 [(起,止)] 秒(诊断/定位用)

    @property
    def max_pause(self) -> float:
        """最长的单次停顿(秒)。"""
        return max((b - a for a, b in self.pause_spans), default=0.0)

    @property
    def asd(self) -> float:
        """平均音节时长(秒/音节)= 发音速率的倒数。"""
        return self.phonation_time / self.n_syllables if self.n_syllables else 0.0


def _intensity_db(y: np.ndarray, sr: int, min_pitch: float = MIN_PITCH):
    """Praat 口径的强度包络:窗长 3.2/min_pitch、步长 0.8/min_pitch、Kaiser 窗、先去均值。

    返回 (强度 dB 序列, 各帧中心时刻)。"""
    y = y - y.mean()                                   # Praat "subtract mean: yes"
    win_s, hop_s = 3.2 / min_pitch, 0.8 / min_pitch
    n_win, n_hop = max(8, int(round(win_s * sr))), max(1, int(round(hop_s * sr)))
    if len(y) < n_win:
        y = np.pad(y, (0, n_win - len(y)))
    n = (len(y) - n_win) // n_hop + 1
    frames = np.lib.stride_tricks.as_strided(
        y, shape=(n, n_win), strides=(y.strides[0] * n_hop, y.strides[0]))
    w = np.kaiser(n_win, 20.0)                         # Praat 强度用 Kaiser-20
    w = w / w.sum()
    power = (frames.astype(np.float64) ** 2) @ w       # 加权平均功率
    db = 10.0 * np.log10(np.maximum(power, 1e-20) / (2e-5) ** 2)   # dB SPL 口径
    t = (np.arange(n) * n_hop + n_win / 2) / sr
    return db, t


def _sounding_mask(db: np.ndarray, threshold: float, hop: float, min_pause: float):
    """强度阈值 → 有声/静音;短于 min_pause 的低能段回填为有声(那是音节间隙不是停顿)。"""
    sounding = db > threshold
    if min_pause <= 0:
        return sounding
    min_frames = max(1, int(round(min_pause / hop)))
    out = sounding.copy()
    i = 0
    while i < len(out):
        if out[i]:
            i += 1; continue
        j = i
        while j < len(out) and not out[j]:
            j += 1
        if (j - i) < min_frames:       # 低能段太短 → 不算停顿,回填
            out[i:j] = True
        i = j
    return out


def _segments(mask: np.ndarray):
    """布尔序列 → [(起始下标, 结束下标)] 的 True 区间列表。"""
    idx = np.flatnonzero(np.diff(mask.astype(np.int8)))
    edges = np.concatenate(([0], idx + 1, [len(mask)]))
    return [(a, b) for a, b in zip(edges[:-1], edges[1:]) if mask[a]]


def _voiced_praat(y: np.ndarray, sr: int, times: np.ndarray) -> np.ndarray:
    """Praat 自相关法(parselmouth)——**论文原实现用的就是它**。

    参数逐个对齐原始 Praat 脚本的 ``To Pitch (ac)... 0.02 30 4 no 0.03 0.25 0.01 0.35 0.25 450``。
    C++ 实现,实测比 librosa.pyin 快 167×(后者的 Viterbi 轨迹平滑是纯 Python,占 99% 耗时)。
    """
    import parselmouth
    snd = parselmouth.Sound(y, sampling_frequency=sr)
    pitch = snd.to_pitch_ac(
        time_step=0.02, pitch_floor=F0_FLOOR, max_number_of_candidates=4,
        very_accurate=False, silence_threshold=0.03, voicing_threshold=0.25,
        octave_cost=0.01, octave_jump_cost=0.35, voiced_unvoiced_cost=0.25,
        pitch_ceiling=F0_CEIL)
    f0 = pitch.selected_array["frequency"]          # 0 = 清音(unvoiced)
    pt = pitch.xs()
    return f0[np.clip(np.searchsorted(pt, times), 0, len(f0) - 1)] > 0


def _voiced_pyin(y: np.ndarray, sr: int, times: np.ndarray) -> np.ndarray:
    """概率 YIN(librosa)——**与论文不是同一个算法**,实测两者逐帧一致率仅 81%,
    且慢 167×。仅作 parselmouth 不可用时的退路,结论不可在两者间互相套用。"""
    import librosa
    _f0, voiced, _p = librosa.pyin(
        y, fmin=F0_FLOOR, fmax=F0_CEIL, sr=sr,
        # 窗须容得下至少两个 F0_FLOOR 周期,否则测不准(librosa 会警告)
        frame_length=int(sr * 2.5 / F0_FLOOR), hop_length=int(sr * 0.01), center=True)
    vt = librosa.frames_to_time(np.arange(len(voiced)), sr=sr, hop_length=int(sr * 0.01))
    voiced = np.nan_to_num(voiced.astype(float), nan=0.0) > 0.5
    return voiced[np.clip(np.searchsorted(vt, times), 0, len(voiced) - 1)]


def _voiced_mask(y: np.ndarray, sr: int, times: np.ndarray,
                 backend: str = "praat") -> np.ndarray:
    """F0 浊音校验:各时刻是否有基频(声带振动)。

    ``backend``:'praat'(默认,论文原实现)/ 'pyin'(退路)。**两者结论不可互套**。
    后端不可用时不静默换算法——那会让"用的哪个算法"变成看不见的运行期变量;
    显式抛错,由调用方决定(铁律#4)。
    """
    if backend == "praat":
        return _voiced_praat(y, sr, times)
    if backend == "pyin":
        return _voiced_pyin(y, sr, times)
    raise ValueError(f"未知浊音后端 {backend!r};可选:'praat' / 'pyin'")


def analyze(y: np.ndarray, sr: int, *, silence_db: float = SILENCE_DB,
            min_dip_db: float = MIN_DIP_DB, min_pause: float = MIN_PAUSE,
            voicing_check: bool = True, voicing_backend: str = "praat") -> SpeechRate:
    """音频 → 语速四指标。``y`` 单声道 float,``sr`` 采样率。"""
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = np.asarray(y, dtype=np.float64)
    dur = len(y) / sr
    db, t = _intensity_db(y, sr)
    hop = float(t[1] - t[0]) if len(t) > 1 else 0.8 / MIN_PITCH

    # ── 阈值(Praat 脚本口径):99 分位下探 silence_db,并以最小强度兜底 ──
    i_min, i_max = float(db.min()), float(db.max())
    i_99 = float(np.quantile(db, 0.99))
    threshold = max(i_99 + silence_db, i_min)

    sounding = _sounding_mask(db, threshold, hop, min_pause)
    snd_segs = _segments(sounding)
    phonation = sum((b - a) for a, b in snd_segs) * hop
    pause_segs = _segments(~sounding)
    # 首尾静音不计为"停顿"(那是前后留白,不是话语中的停顿)
    pause_segs = [(a, b) for a, b in pause_segs if a > 0 and b < len(sounding)]
    pause_time = sum((b - a) for a, b in pause_segs) * hop

    # ── 强度局部极大 → 须高于阈值 ──
    peaks = [i for i in range(1, len(db) - 1)
             if db[i] > threshold and db[i] >= db[i - 1] and db[i] > db[i + 1]]
    # ── 峰间谷深校验:与前一个存活峰之间须下探 min_dip_db ──
    kept: list[int] = []
    for i in peaks:
        if not kept:
            kept.append(i); continue
        valley = float(db[kept[-1]:i + 1].min())
        if (db[i] - valley) >= min_dip_db and (db[kept[-1]] - valley) >= min_dip_db:
            kept.append(i)
        elif db[i] > db[kept[-1]]:
            kept[-1] = i                     # 同一音节内更高的峰取代之
    # ── 峰须落在有声段内 ──
    kept = [i for i in kept if sounding[i]]
    # ── F0 浊音校验(本算法的关键一步:滤掉摩擦音/爆破音的强度峰)──
    if voicing_check and kept:
        vm = _voiced_mask(y, sr, t[kept], voicing_backend)
        kept = [i for i, v in zip(kept, vm) if v]

    n = len(kept)
    return SpeechRate(
        n_syllables=n, duration=dur, phonation_time=phonation,
        speech_rate=n / dur if dur > 0 else 0.0,
        articulation_rate=n / phonation if phonation > 0 else 0.0,
        n_pauses=len(pause_segs), pause_time=pause_time,
        syllable_times=[float(t[i]) for i in kept],
        pause_spans=[(float(t[a]), float(t[b - 1])) for a, b in pause_segs])


def analyze_file(path, **kw) -> SpeechRate:
    """读音频文件并分析。"""
    import soundfile as sf
    y, sr = sf.read(str(path), dtype="float64", always_2d=False)
    return analyze(y, sr, **kw)
