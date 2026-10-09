"""声纹参考质量评分 —— 纯声学启发式(numpy + soundfile,无重推理框架)。

给一段人声打"作声纹克隆参考的适配度"分 ∈[0,1]:越高越适合当 TTS 声线/情绪参考。
供 S02 声线参考选优、A2 声纹入库筛选**共用一套逻辑**(单一逻辑,别各写一份)。

评分构成——两类因子:
  · 质量分(加权和):时长甜区 + 响度稳定 + 电平充足;
  · 淘汰门(乘法):语音占比(无声→0)+ 无削波(削波→0)。
纯声学、可单测、不引推理框架、不动 pyproject。语音帧判定走 ``pause_detect``(无声核心以外即语音)。
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np

from .pause_detect import detect_pauses


def _sweet(x: float, lo: float, hi: float) -> float:
    """甜区映射:落在 [lo,hi] 内满分 1.0;低于 lo 线性升、高于 hi 反比降,夹到 [0,1]。"""
    if x <= 0:
        return 0.0
    if x < lo:
        return max(0.0, x / lo)
    if x > hi:
        return max(0.0, hi / x)
    return 1.0


def _sweet_up(x: float, lo: float, hi: float) -> float:
    """线性升映射:≤lo→0,≥hi→1,中间线性。用于把 dB 量(SNR/HNR)压到 [0,1]。"""
    if hi <= lo:
        return 0.0
    return float(min(1.0, max(0.0, (x - lo) / (hi - lo))))


def _hnr_db(x: np.ndarray, sr: int, *, fmin: float = 70.0, fmax: float = 400.0,
            frame: float = 0.04, hop: float = 0.02) -> float:
    """帧级自相关谐波性 → 平均 HNR(dB):清晰浊音高,噪声/气声/掺伴奏低。

    只统计有能量的帧;每帧 FFT 自相关,取基音 lag 区间峰值 r,HNR=10·log10(r/(1−r))。
    向量化(所有有声帧一次 rfft)。信号太短/全静音返回 -10。"""
    wl, hl = int(frame * sr), int(hop * sr)
    if wl < 4 or x.size < wl:
        return -10.0
    nfr = 1 + (x.size - wl) // hl
    idx = np.arange(wl)[None, :] + hl * np.arange(nfr)[:, None]
    F = x[idx]
    energy = (F * F).sum(axis=1)
    if energy.max() <= 0:
        return -10.0
    F = F[energy > 0.05 * energy.max()]                 # 跳静音帧
    if F.shape[0] == 0:
        return -10.0
    F = F - F.mean(axis=1, keepdims=True)               # 去 DC(否则自相关被直流拖偏)
    nfft = 1 << (2 * wl - 1).bit_length()
    spec = np.fft.rfft(F, nfft, axis=1)
    ac = np.fft.irfft((spec * np.conj(spec)).real, nfft, axis=1)[:, :wl]
    lo, hi = max(1, int(sr / fmax)), min(wl - 1, int(sr / fmin))
    if hi <= lo:
        return -10.0
    corr = wl / (wl - np.arange(lo, hi))               # 去线性自相关三角偏置(高 lag 重叠样本少)
    r = (ac[:, lo:hi] / (ac[:, 0:1] + 1e-9)) * corr[None, :]
    r = np.clip(r.max(axis=1), 1e-4, 0.9999)
    return float(np.mean(10.0 * np.log10(r / (1.0 - r))))


def voice_ref_components(samples: np.ndarray, sr: int, *,
                         dur_sweet: tuple[float, float] = (3.0, 10.0),
                         level_sweet: tuple[float, float] = (0.03, 0.5)) -> dict:
    """返回评分的**各维度分量**(供诊断/调权重),不止最终分。

    质量项(加权和):dfit 时长甜区(0.20)· **hnr 谐噪比(0.30)** · **snr 信噪比(0.25)** ·
    rms_stability 响度稳定(0.10)· level 电平(0.15);
    淘汰门(乘法):gate_voice(语音占比,<30%→压向 0=纯静音/底噪)、gate_clip(削波→清零)。
    hnr/snr 是**在干净人声间也有梯度**的纯净度维度(区分残余伴奏/底噪/气声);dfit/level/clip
    对 Demucs 人声多为惰性(见批量评估)。score=quality·gate_voice·gate_clip。空/坏输入返回全 0。
    """
    zero = {k: 0.0 for k in ("dur", "dfit", "rms_stability", "level", "voiced_ratio",
                             "gate_voice", "clip_ratio", "gate_clip", "snr_db", "snr",
                             "hnr_db", "hnr", "quality", "score")}
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    n = x.size
    if n == 0 or sr <= 0:
        return dict(zero)
    dur = n / sr

    win = max(1, int(0.025 * sr))          # 25ms 帧(非重叠)算逐帧 RMS
    nf = n // win
    if nf < 1:
        return dict(zero)
    rms = np.sqrt((x[:nf * win].reshape(nf, win) ** 2).mean(axis=1) + 1e-12)

    centers = (np.arange(nf) + 0.5) * win / sr          # 语音帧 = 帧中心不在 pause_detect 无声核心里(全项目唯一静音判定)
    voiced = np.ones(nf, dtype=bool)
    for a, b in detect_pauses(x, sr).cores:
        voiced[(centers >= a) & (centers < b)] = False
    voiced_ratio = float(voiced.mean())
    vr = rms[voiced]

    cv = float(vr.std() / (vr.mean() + 1e-9)) if vr.size >= 2 else 1.0
    rms_stability = 1.0 / (1.0 + cv)
    clip_ratio = float((np.abs(x) >= 0.99).mean())
    mean_v = float(vr.mean()) if vr.size else 0.0

    # SNR 代理:有声中位能量 vs 底噪(最静 10% 帧)——残余伴奏/底噪填满间隙则底噪抬高、SNR 降
    floor = float(np.mean(np.sort(rms)[:max(1, rms.size // 10)]))
    sig = float(np.median(vr)) if vr.size else 0.0
    snr_db = 20.0 * np.log10((sig + 1e-9) / (floor + 1e-9))
    snr = _sweet_up(snr_db, 6.0, 30.0)
    hnr_db = _hnr_db(x, sr)
    hnr = _sweet_up(hnr_db, 2.0, 12.0)   # 实测 Demucs 人声 HNR 多在 -2~12dB,按此标定

    dfit = _sweet(dur, *dur_sweet)
    level = _sweet(mean_v, *level_sweet)
    # HNR(谐波纯净度)是 Demucs 人声上真有梯度的主纯净度维度;SNR 代理多饱和(分离后间隙已很静)
    # → 降权作粗噪门。dfit 在真实变长段上活(排太短/太长),level/clip 惰性。
    quality = (0.20 * dfit + 0.40 * hnr + 0.15 * snr
               + 0.10 * rms_stability + 0.15 * level)
    gate_voice = min(1.0, voiced_ratio / 0.30)
    gate_clip = max(0.0, 1.0 - 8.0 * clip_ratio)
    score = float(np.clip(quality * gate_voice * gate_clip, 0.0, 1.0))
    return {"dur": dur, "dfit": dfit, "rms_stability": rms_stability, "level": level,
            "voiced_ratio": voiced_ratio, "gate_voice": gate_voice,
            "clip_ratio": clip_ratio, "gate_clip": gate_clip,
            "snr_db": snr_db, "snr": snr, "hnr_db": hnr_db, "hnr": hnr,
            "quality": quality, "score": score}


def voice_ref_score(samples: np.ndarray, sr: int, *,
                    dur_sweet: tuple[float, float] = (3.0, 10.0),
                    level_sweet: tuple[float, float] = (0.03, 0.5)) -> float:
    """给一段(单声道优先)人声打作声纹参考的适配度分 ∈[0,1](voice_ref_components 的最终分)。"""
    return voice_ref_components(samples, sr, dur_sweet=dur_sweet,
                                level_sweet=level_sweet)["score"]

def speech_rate(samples: np.ndarray, sr: int) -> float:
    """估算语速(音节/秒),**无需 ASR** —— 委托 [[speech_rate]] 模块的发音速率(扣除停顿)。

    **本函数不再自带实现**(铁律#1):原先这里有一份"轻量版 De Jong-Wempe"启发式,与
    ``media/speech_rate.py`` 的完整实现并存 = 两套口径。实测 600 条真人声样本(真值=汉字数/
    净发音时长),旧启发式系统性高估 28.2%、与真值相关仅 r=0.33,且**几乎所有候选都落进
    speech_rate_score 的甜区 (3.0,7.0) → 该评分项形同虚设**;完整实现偏差 +3.3%、r=0.78。
    故整份删除改为委托,S02 与 S05 共用同一口径。

    参数只留 ``samples``/``sr``:旧的 prominence_db/min_syllable_gap 等是那套启发式的调参旋钮,
    随实现一并移除(唯一调用方 s02_speaker_tracks 本就只传位置参数)。
    测不出(太短/无声/无音节核)返回 0.0,与旧行为一致 —— ``speech_rate_score`` 据此给中性分。
    """
    from .speech_rate import analyze

    x = np.asarray(samples, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr <= 0 or x.size < int(0.25 * sr):
        return 0.0
    try:
        return float(analyze(x, sr).articulation_rate)
    except Exception:  # noqa: BLE001 — 打分是择优辅助,测不出就交给中性分,不该拖垮选参考
        return 0.0


def speech_rate_score(rate: float, *, sweet: tuple[float, float] = (4.0, 7.0)) -> float:
    """语速正常度 ∈[0,1](音节/秒):落 sweet 带满分,偏离两侧线性/反比降;rate=0(测不出)→ 中性 0.5。

    下限 3.0→4.0(2026-09-26):旧下限配的是 ``speech_rate`` 那份系统性高估 28% 的启发式,
    换成准确测量后 3.0 太松——实测真人声中位 4.06、p10 2.74,下限 3.0 等于把偏慢的候选
    也判满分。抬到 4.0 让"明显偏慢"的参考真正被扣分。"""
    if rate <= 0:
        return 0.5
    lo, hi = sweet
    if rate < lo:
        return max(0.0, rate / lo)
    if rate > hi:
        return max(0.0, hi / rate)
    return 1.0


def score_span(audio_path: Union[str, Path], start_sec: float, dur_sec: float, *,
               max_sec: float = 10.0) -> float:
    """读取 audio_path 的 [start, start+min(dur,max_sec)] 区间(单声道化)并打分。
    读取失败/空区间返回 0——调用方据此排序,坏候选自然沉底。"""
    import soundfile as sf

    p = str(audio_path)
    if dur_sec <= 0:
        return 0.0
    try:
        sr = int(sf.info(p).samplerate)
        if sr <= 0:
            return 0.0
        frames = int(min(dur_sec, max_sec) * sr)
        if frames <= 0:
            return 0.0
        x, sr = sf.read(p, start=max(0, int(start_sec * sr)), frames=frames,
                        dtype="float32")
    except Exception:  # noqa: BLE001 — 读不到即坏候选,给 0 让它沉底
        return 0.0
    return voice_ref_score(x, sr)
