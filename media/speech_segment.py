"""SpeechSegmentEngine: 单说话人纯人声轨 → ASR 前的语义/语段切分(≤max_dur,逼近满,不切碎句)。

**SHAS**(Supervised Hybrid Audio Segmentation,Tsiamas et al., Interspeech 2022)——语音翻译界
把长音频切成语义单元喂 ASR/ST 的标准件:冻结的 XLS-R 特征 + **训练过的逐帧"在段内"分类头** →
每帧边界概率;**概率分治(pDAC)** 在概率最低帧(=最像"句/语段之间")递归切,直到所有段 ≤max。
比 VAD/能量启发式强(保留 95–98% 人工切分 BLEU vs 87–93%),跨语言零样本可用。

分类头 / prepare_wav2vec / pdac 移植自 mt-upc/SHAS(MIT License, Copyright (c) 2022 MT@UPC),
仅适配本仓 BaseModel + 本地权重加载。与官方 ``src/supervised_hybrid/segment.py`` 的差异(2026-09-14 逐行对照):
- ``not_strict``(官方有,曾被移植删掉,现已按官方补回):真·无段外帧(最低概率 > threshold)时保留整段超长,**绝不因时长上限硬切**。
- 严格模式"找不到两侧都 >min 的切点"兜底:官方复用 while 循环**最后一次尝试**(概率最高帧)的切分结果;本移植改为概率**最低**帧强切。
  ``not_strict=True`` 时不走该分支。
- 默认参数偏离官方(官方 max 18 / min 0.2 / threshold 0.5,README 建议 max 14–18):本类默认 max 30 / min 2.0,调用方可显式传官方值。

权重来源(2026-11 起):分类头 ckpt 在 ``checkpoints/shas/multilingual.pt``,加载顺序
本地 → **Atelier 模型镜像**(`atelier-models`,带 sha256;上游 Google Drive 链接已 404)→ 上游(仅历史兜底);
三处都拿不到时**降级为能量切分**并打 WARN,不让整条任务失败(见 ``_load_impl`` / ``_energy_probs``)。
骨干 ``facebook/wav2vec2-xls-r-300m`` 在 ``checkpoints/hf_cache/``。任意域可调用(执行槽串行)。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np

logger = logging.getLogger(__name__)
from ..base import BaseModel, fetch_gdrive, fetch_model, load_local_first, models_dir

_INPUT_SR = 16000
_FRAME_RATE = 49.95        # XLS-R 输出帧率(16000/320,论文标定)
_HIDDEN = 1024             # xls-r-300m 隐藏维


# ── 移植自 mt-upc/SHAS(MIT)——分类头 + 骨干裁剪(torch 在函数内注入,避免模块级 import)──
def _build_classifier(torch, d_model: int, n_transformer_layers: int):
    class SegmentationFrameClassifer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            if n_transformer_layers:
                self.transformer = torch.nn.TransformerEncoder(
                    torch.nn.TransformerEncoderLayer(
                        d_model, nhead=8, activation="gelu",
                        batch_first=True, norm_first=True),
                    num_layers=n_transformer_layers)
            self.dropout = torch.nn.Dropout(p=0.1)
            self.layer_norm = torch.nn.LayerNorm(d_model)
            self.classification_layer = torch.nn.Linear(d_model, 1)

        def forward(self, x, attention_mask):
            attention_mask = ~attention_mask.bool()
            x = self.dropout(x)
            if hasattr(self, "transformer"):
                x = self.transformer(x, src_key_padding_mask=attention_mask)
            return self.classification_layer(self.layer_norm(x)).squeeze(-1)

    return SegmentationFrameClassifer()


def _prepare_wav2vec(torch, Wav2Vec2Model, model_name: str, keep_layers: int, cache_dir: str):
    """载 XLS-R,只留前 keep_layers 层(其余换 Identity),末层 norm 也换 Identity。SHAS 原法。"""
    m = load_local_first(   # 本地优先:缓存齐则离线直载;缺/残才联网补(公开 XLS-R)
        lambda: Wav2Vec2Model.from_pretrained(model_name, cache_dir=cache_dir, use_safetensors=True), desc="XLS-R 骨干")
    m.encoder.layers = torch.nn.ModuleList(
        [ly for i, ly in enumerate(m.encoder.layers) if i < keep_layers])
    m.encoder.layer_norm = torch.nn.Identity()
    return m.eval()


# ── pDAC(移植自 SHAS,MIT)——概率最低帧递归切至 ≤max ──────────────────────────
@dataclass
class _Segment:
    start: int
    end: int
    probs: np.ndarray

    @property
    def duration(self) -> float:
        return (self.end - self.start) / _FRAME_RATE


def _trim(sgm: _Segment, threshold: float) -> _Segment:
    idx = np.where(sgm.probs >= threshold)[0]
    if not len(idx):
        return _Segment(sgm.start, sgm.start, np.empty([0]))
    i, j = idx[0], idx[-1] + 1
    return _Segment(sgm.start + i, sgm.start + j, sgm.probs[i:j])


def _split_and_trim(sgm: _Segment, split_idx: int, threshold: float):
    pa = sgm.probs[:split_idx]
    a = _Segment(sgm.start, sgm.start + len(pa), pa)
    pb = sgm.probs[split_idx + 1:]
    b = _Segment(a.end + 1, sgm.end, pb)
    return _trim(a, threshold), _trim(b, threshold)


def _pdac(probs: np.ndarray, max_len: float, min_len: float, threshold: float,
          not_strict: bool = False) -> list[_Segment]:
    """官方 pdac:在概率最低帧递归二分直到各段 < max_len(两侧须 > min_len)。

    ``not_strict=True``(官方同名开关):按概率升序试切点时,一旦候选帧概率 > threshold(=该段内已无"段外"帧,
    再切必切进语义内部)→ **保留整段(可超 max_len)**;找不到合规切点时同样保留整段。即时长上限只在存在真
    段界时生效,绝不强切。``False`` = 严格模式(兜底强切,见模块说明的移植差异)。"""
    out: list[_Segment] = []
    root = _trim(_Segment(0, len(probs), probs), threshold)

    def rec(sgm: _Segment) -> None:
        if sgm.duration < max_len:
            out.append(sgm)
            return
        order = np.argsort(sgm.probs)                     # 概率升序:最低=最像边界
        j = 0
        while j < len(order):
            split_idx = int(order[j])
            if not_strict and sgm.probs[split_idx] > threshold:   # 官方:无段外帧可切 → 保留整段
                out.append(sgm)
                return
            a, b = _split_and_trim(sgm, split_idx, threshold)
            if a.duration > min_len and b.duration > min_len:
                rec(a); rec(b)
                return
            j += 1
        if not_strict:                                    # 官方:找不到合规切点 → 保留整段
            out.append(sgm)
            return
        # 严格模式兜底强切(移植差异:官方复用最后一次尝试的切分,此处取概率最低帧)
        a, b = _split_and_trim(sgm, int(order[0]), threshold) if len(order) else (sgm, None)
        if a.duration > min_len:
            rec(a)
        if b is not None and b.duration > min_len:
            rec(b)

    if root.duration > 0:
        rec(root)
    return out


def _energy_probs(y: np.ndarray) -> np.ndarray:
    """降级用:逐帧 RMS → 归一到 [0,1] 的"在段内"概率(静音≈0,说话≈1)。

    与 ``_frame_probs`` 的输出同构(同一帧率),所以 ``_pdac`` 不用改:只是把"哪里像段界"
    从模型判断换成"哪里最安静"。比 VAD 阈值法多一层递归切分,粗细够用。
    """
    hop = max(1, int(round(_INPUT_SR / _FRAME_RATE)))
    frames = max(1, y.shape[0] // hop)
    block = y[:frames * hop].astype("float64", copy=False).reshape(frames, hop)
    rms = np.sqrt(np.mean(np.square(block), axis=1))
    scale = float(np.percentile(rms, 95)) if rms.size else 0.0
    if scale <= 0:
        return np.zeros(frames, dtype="float32")
    return np.clip(rms / scale, 0.0, 1.0).astype("float32")


class SpeechSegmentEngine(BaseModel[list]):
    """单人纯人声轨 → [(start,end)] 语义单元(SHAS:XLS-R + 训练分类头 + pDAC,≤max_dur)。
    
    接口地址：engines.SpeechSegmentEngine
    
    输入（data 为 JSON 对象）：
      init：构造参数对象，可省略。
      kwargs：推理参数对象，按下方参数填写。
      args：位置参数数组，可省略；与 kwargs 对应同一套推理参数，不重复填写。
    
    构造参数（data.init）：
      device_id：Optional[int]；可省略，默认 None。
    
    推理参数（data.kwargs）：
      input_data：Union[str, Path, np.ndarray]；必填。
      max_dur：Optional[float]；可省略，默认 None。
      min_dur：Optional[float]；可省略，默认 None。
      not_strict：bool；可省略，默认 False。
    
    参数与结果说明：
    ``not_strict=True`` = 官方非严格 pDAC:无真段界时保留超长段、绝不因 max_dur 强切(见 ``_pdac``)。
    
    返回值：
      list[tuple[float, float]]
      普通值直接返回；图像、数组和张量返回引擎域文件引用，可传给后续引擎还原。
    
    执行约定：
      本域内串行完成加载、推理和资源释放；失败返回 execution_failed。
      call_id 可选，用于业务调用去重与取消；不传时采用内核 message_id。
      job_id、attempt、step 为可选审计字段。模型依赖与权重在实际调用时检查。
    """

    HEAVY_INFERENCE = True     # 载 XLS-R + 分类头上 GPU:base 闸 + 内核纪律检查对拍,仅管线执行上下文可用
    VRAM_GB = 3.0
    ENV = 'speech'

    _CKPT = ("shas", "multilingual.pt")   # SHAS 多语言分类头 ckpt
    # Atelier 模型镜像(atelier-models)里的一份原样搬运:资产名 / sha256 / 字节数。
    # 上游 GDrive 链接 2026-11 起 404(mt-upc/SHAS#7),镜像才是主下载路径。
    _CKPT_MIRROR = ("shas-multilingual-3bbb8e8787e3.pt",
                    "3bbb8e8787e3772512c47002a5d03b2897c96d8cfd85198201c1b3f7322fe212",
                    67222289)
    _CKPT_GDRIVE_ID = "1GzwhzbHBFtwDmQPKoDOdAfESvWBrv_wB"   # 上游原文件(已失效,仅留作历史兜底)
    _HF_CACHE_SUB = "hf_cache"            # XLS-R 骨干缓存(checkpoints/hf_cache)

    _MAX_DUR = 30.0            # 段长硬顶
    _MIN_DUR = 2.0            # 段最短(pDAC 两侧下限)
    _THRESHOLD = 0.5          # 帧"在段内"概率阈(trim/split 用)
    _WIN_SEC = 20.0          # 推理分窗(秒),重叠 W/2 平均消边缘不可靠
    _NOISE_MIN = 0.2         # 短于此的段视为噪声碎屑丢弃

    def __init__(self, device_id: Optional[int] = None) -> None:
        super().__init__()
        self._degraded = False     # 分类头不可用 → 能量切分兜底(见 _load_impl)
        if device_id is not None:
            self.device = f"cuda:{device_id}" if device_id >= 0 else "cpu"

    # ── 加载 ──────────────────────────────────────────────────────────────────
    def _fetch_ckpt(self, dest: Path) -> None:
        """分类头兜底下载:Atelier 镜像(带 sha256)优先,上游 GDrive 只作历史兜底。"""
        asset, sha256, size = self._CKPT_MIRROR
        try:
            fetch_model(asset, dest, sha256, size=size, desc="SHAS 多语言分类头")
            return
        except Exception as exc:  # noqa: BLE001 —— 镜像不可用再试上游
            logger.warning("镜像取分类头失败,回退上游 GDrive(该链接 2026-11 起已 404): %s",
                           str(exc)[:200], extra={'layer': "ENGINES", 'component': "SpeechSegment"})
        fetch_gdrive(self._CKPT_GDRIVE_ID, dest, desc="SHAS 多语言分类头")

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        ckpt_path = models_dir().joinpath(*self._CKPT)
        try:
            self._load_model(ckpt_path, device_id)
        except Exception as exc:  # noqa: BLE001 —— 权重拿不到不该让整条任务失败
            self.model = None
            self._degraded = True
            self._model_source = "degraded:energy-segmentation"
            logger.warning(
                "SHAS 分类头不可用,降级为能量切分(语段边界会变粗,不影响可跑):%s;"
                "补装说明见 github.com/NomadAnget/atelier-models/models/shas-multilingual",
                exc, extra={'layer': "ENGINES", 'component': "SpeechSegment"})

    def _load_model(self, ckpt_path: Path, device_id: Optional[str]) -> None:
        import torch
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

        dev = str(device_id if device_id is not None else self.device)
        ckpt = load_local_first(   # 本地优先:缺/坏则兜底下载后重载(镜像 → 上游)
            lambda: torch.load(str(ckpt_path), map_location=dev, weights_only=False),
            fetch=lambda: self._fetch_ckpt(ckpt_path),
            desc="SHAS 多语言分类头")
        args = ckpt["args"]
        model_name = getattr(args, "model_name", "facebook/wav2vec2-xls-r-300m")
        keep = int(getattr(args, "wav2vec_keep_layers"))
        n_tl = int(getattr(args, "classifier_n_transformer_layers"))
        cache = str(models_dir() / self._HF_CACHE_SUB)

        self.model = _prepare_wav2vec(torch, Wav2Vec2Model, model_name, keep, cache).to(dev)
        self.sfc = _build_classifier(torch, _HIDDEN, n_tl).to(dev)
        self.sfc.load_state_dict(ckpt["state_dict"])
        self.sfc.eval()
        self.feat = load_local_first(   # 本地优先:缓存齐则离线直载;缺/残才联网补
            lambda: Wav2Vec2FeatureExtractor.from_pretrained(model_name, cache_dir=cache),
            desc="XLS-R 特征提取器")
        self._model_source = str(ckpt_path)
        logger.info("SHAS 载入:骨干=%s(留 %d 层)分类头 %d 层", model_name, keep, n_tl, extra={'layer': "ENGINES", 'component': "SpeechSegment"})

    # ── 推理:整轨 → 段 ──────────────────────────────────────────────────────────
    def _infer_impl(self, input_data: Union[str, Path, np.ndarray], *,
                    max_dur: Optional[float] = None, min_dur: Optional[float] = None,
                    not_strict: bool = False,
                    ) -> list[tuple[float, float]]:
        """``not_strict=True`` = 官方非严格 pDAC:无真段界时保留超长段、绝不因 max_dur 强切(见 ``_pdac``)。"""
        import librosa

        max_dur = float(max_dur if max_dur is not None else self._MAX_DUR)
        min_dur = float(min_dur if min_dur is not None else self._MIN_DUR)
        if not (max_dur > 0 and 0 <= min_dur < max_dur):
            raise ValueError(f"SHAS 参数非法:须 max_dur>0 且 0<=min_dur<max_dur,收到 max={max_dur} min={min_dur}")
        if not isinstance(not_strict, bool):
            raise TypeError(f"not_strict 须为 bool,收到 {type(not_strict).__name__}")
        if isinstance(input_data, np.ndarray):
            y = input_data.astype("float32")
        else:
            y = np.asarray(librosa.load(str(input_data), sr=_INPUT_SR, mono=True)[0], dtype="float32")
        if y.shape[0] < int(0.5 * _INPUT_SR):
            return []

        # 分类头缺失时走能量曲线:同样的 pDAC,只是"在段内"的概率换成归一化帧能量。
        probs = _energy_probs(y) if self._degraded else self._frame_probs(y)
        segs = _pdac(probs, max_dur, min_dur, self._THRESHOLD, not_strict)
        out = [(round(s.start / _FRAME_RATE, 3), round(s.end / _FRAME_RATE, 3))
               for s in segs if s.duration >= self._NOISE_MIN]
        out.sort()
        n_over = sum(1 for a, b in out if b - a >= max_dur)
        logger.info("SHAS 切分%s:%.0fs → %d 段(max=%.0fs min=%.1fs %s,超长保留 %d 段)",
                    "(能量降级)" if self._degraded else "",
                    y.shape[0] / _INPUT_SR, len(out), max_dur, min_dur, "非严格" if not_strict else "严格", n_over,
                    extra={'layer': "ENGINES", 'component': "SpeechSegment"})
        return out

    def _frame_probs(self, y: np.ndarray) -> np.ndarray:
        """分窗(重叠 W/2)跑 XLS-R + 分类头 → sigmoid 概率,拼回全轨帧网格(重叠区平均)。"""
        import torch

        dev = self.device
        total_f = max(1, int(round(y.shape[0] / _INPUT_SR * _FRAME_RATE)))
        acc = np.zeros(total_f, dtype="float64")
        cnt = np.zeros(total_f, dtype="float64")
        win = int(self._WIN_SEC * _INPUT_SR)
        hop = max(1, int(self._WIN_SEC / 2 * _INPUT_SR))
        pos = 0
        with torch.inference_mode():
            while pos < y.shape[0]:
                chunk = y[pos:pos + win]
                if chunk.shape[0] < int(0.3 * _INPUT_SR) and pos > 0:
                    break
                inp = self.feat(chunk, sampling_rate=_INPUT_SR, return_tensors="pt")
                iv = inp.input_values.to(dev)
                am = inp.get("attention_mask")
                hid = self.model(iv, attention_mask=am.to(dev) if am is not None else None).last_hidden_state
                t = hid.shape[1]
                out_mask = torch.ones(1, t, dtype=torch.long, device=dev)
                p = torch.sigmoid(self.sfc(hid, out_mask))[0].float().cpu().numpy()
                off = int(round(pos / _INPUT_SR * _FRAME_RATE))
                end = min(off + p.shape[0], total_f)
                if end > off:
                    acc[off:end] += p[:end - off]
                    cnt[off:end] += 1.0
                if pos + win >= y.shape[0]:
                    break
                pos += hop
        cnt[cnt == 0] = 1.0
        return (acc / cnt).astype("float32")
