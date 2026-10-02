"""声纹参考提取(管线通用):音频 + 各声线的候选区间 → 每个声线一份参考音频 + 它的声纹。

调用::

    refs = build_voice_refs(vocals_path, {"SPEAKER_00": spans0, "SPEAKER_01": spans1}, out_dir)
    refs["SPEAKER_00"].audio / .embedding / .seconds

区间写 ``(起, 止)`` 取自 ``vocals_path``;写 ``(起, 止, 文件)`` 取自该文件——同一声线的候选可分布在多条音轨文件上
(如续接后的多条输出轨)。

候选区间由调用方给(应已扣掉他人同时说话处);声纹引擎在此内部载入一次、全部声线共用。下游用途:配音声线克隆
(参考音频)、声纹归属与同声合并(参考音频的声纹)。

每个声线(自 video S02 ``_extract_refs`` 原样抽出):
  1. 候选 = 区间中 ≥ ``REF_MIN`` 的段,按时长取前 ``CANDIDATES`` 个;一个都没有 → 取最长区间前 ``REF_MAX`` 秒。
  2. 逐候选(评分切片 ≤ ``REF_MAX``):声纹、语速、音质三维。质心 = 有效声纹均值再 L2 归一;门(静音 / 削波)
     硬挡;软分 = 0.5·声纹贴近质心 + 0.3·语速 + 0.2·音质——声纹让参考最贴该声线(外人段离质心远自然沉底),
     语速偏好自然段(排急读/拖腔),音质挡底噪。全被门挡 → 退回音质总分。
  3. 分优先、同分取长(少接缝),贪心拼到 ~``REF_MAX`` 秒(每段 ≥ ``REF_MIN``);逐段降噪截取后拼成一条。
  4. 参考音频的声纹(≥ ``EMB_MIN`` 才抽,否则 None)。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np

from . import audio_quality
from .ffmpeg_tools import FfmpegTools
from .speaker_embedding import EMB_MIN, SpeakerEmbeddingEngine

REF_MIN = 1.0          # 候选段最短 / 拼接时每段最短(秒)
REF_MAX = 15.0         # 参考拼接上限(秒),亦为单候选评分切片上限
CANDIDATES = 12        # 进声学评分的候选段上限(按时长取前 N,限开销)
_SR = 16000

Span = tuple  # (起, 止) 或 (起, 止, 文件)


@dataclass
class VoiceRef:
    """一个声线的参考:``audio`` 降噪拼接的参考音频;``embedding`` 该参考音频的声纹(L2 归一;过短为 None)。"""
    audio: Path
    embedding: Optional[np.ndarray]
    seconds: float                                       # 参考音频实长(秒)
    spans: list[Span] = field(default_factory=list)      # 拼进参考的原轴区间(拼接序;非默认文件的带文件)
    candidates: int = 0                                  # 参与评分的候选数(0 = 无 ≥REF_MIN 段,取最长区间)


def build_voice_refs(
    source: Union[str, Path],
    voices: dict[str, Sequence[Span]],
    out_dir: Union[str, Path],
) -> dict[str, VoiceRef]:
    """``source`` 默认音频文件;``voices`` 声线名 → 候选区间(秒,原轴;``(起, 止)`` 或 ``(起, 止, 文件)``);
    参考写到 ``out_dir/<声线名>.wav``。区间为空的声线不出参考(不在返回里)。"""
    import librosa
    import soundfile as sf

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    default = Path(source)
    cache: dict[Path, np.ndarray] = {}

    def audio_of(f: Path) -> np.ndarray:
        if f not in cache:
            cache[f] = np.asarray(librosa.load(str(f), sr=_SR, mono=True)[0], dtype="float32")
        return cache[f]

    refs: dict[str, VoiceRef] = {}
    with SpeakerEmbeddingEngine() as emb:
        def embed(a: np.ndarray, sr: int) -> Optional[np.ndarray]:
            return emb.infer(np.asarray(a, dtype="float32"), sr, quiet=True) if len(a) >= int(sr * EMB_MIN) else None

        for name, spans in voices.items():
            spans3 = [(float(s_[0]), float(s_[1]), Path(s_[2]) if len(s_) > 2 else default) for s_ in spans if s_[1] > s_[0]]
            if not spans3:
                continue
            out = out_dir / f"{name}.wav"
            chosen, n_cand = _choose(spans3, audio_of, embed)
            parts = []
            for k, (a, b, f) in enumerate(chosen):       # 逐段降噪截取 → 拼接
                tp = out_dir / f"{name}_p{k}.wav"
                FfmpegTools.extract_audio_segment(source=f, output=tp, span=(a, b), denoise=True)
                parts.append(np.asarray(librosa.load(str(tp), sr=_SR, mono=True)[0], dtype="float32"))
                tp.unlink(missing_ok=True)
            sf.write(str(out), np.concatenate(parts), _SR)
            a, asr = sf.read(str(out))                   # 声纹取自写盘后的参考音频(与下游克隆所用一致)
            a = a.mean(axis=1) if getattr(a, "ndim", 1) > 1 else a
            refs[name] = VoiceRef(audio=out, embedding=embed(a, asr), seconds=len(a) / float(asr),
                                  spans=[(a_, b_) if f == default else (a_, b_, f) for a_, b_, f in chosen],
                                  candidates=n_cand)
    return refs


def _choose(spans: list, audio_of, embed) -> tuple[list, int]:
    """候选评分 + 贪心拼接 → (选中区间 (起, 止, 文件), 候选数)。无 ≥REF_MIN 候选 → 最长区间前 REF_MAX 秒、候选数 0。"""
    cands = sorted((c for c in spans if c[1] - c[0] >= REF_MIN), key=lambda c: c[1] - c[0], reverse=True)[:CANDIDATES]
    if not cands:
        a, b, f = max(spans, key=lambda s: s[1] - s[0])
        return [(a, min(b, a + REF_MAX), f)], 0
    infos: list[dict] = []                               # 逐候选:声纹 + 语速 + 音质(评分切片 ≤REF_MAX)
    for a, b, f in cands:
        seg = audio_of(f)[max(0, int(a * _SR)): int(min(b, a + REF_MAX) * _SR)]
        infos.append({"a": a, "b": b, "f": f, "emb": embed(seg, _SR),
                      "rate": audio_quality.speech_rate(seg, _SR),
                      "comp": audio_quality.voice_ref_components(seg, _SR)})
    embs = [it["emb"] for it in infos if it["emb"] is not None]
    centroid = None
    if embs:                                             # 声纹质心(有效声纹均值,再 L2 归一)
        centroid = np.mean(np.stack(embs), axis=0)
        centroid = centroid / (np.linalg.norm(centroid) + 1e-9)
    scored: list = []        # 门(静音/削波)硬挡;软分 0.5 声纹 + 0.3 语速 + 0.2 音质
    for it in infos:
        comp = it["comp"]
        if comp["gate_voice"] < 0.5 or comp["gate_clip"] < 0.5:
            continue
        vp = (max(0.0, float(np.dot(it["emb"], centroid)))
              if (centroid is not None and it["emb"] is not None) else 0.0)
        scored.append((0.5 * vp + 0.3 * audio_quality.speech_rate_score(it["rate"])
                       + 0.2 * comp["quality"], it["a"], it["b"], it["f"]))
    if not scored:                                       # 全被门挡 → 退回音质分,不至于无参考
        scored = [(it["comp"]["score"], it["a"], it["b"], it["f"]) for it in infos]
    scored.sort(key=lambda x: (x[0], x[2] - x[1]), reverse=True)
    chosen: list = []
    total = 0.0
    for _sc, a, b, f in scored:
        if total >= REF_MAX:
            break
        take = min(b - a, REF_MAX - total)
        if take < REF_MIN:
            continue
        chosen.append((a, a + take, f))
        total += take
    return chosen, len(cands)
