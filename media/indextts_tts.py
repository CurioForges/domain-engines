from __future__ import annotations

import contextlib
import logging
import re
import threading
from pathlib import Path
from typing import Optional

import soundfile as sf
import torch
import torchaudio
from ... import logger

from ..base import BaseModel


class IndexTTSEngine(BaseModel):
    """IndexTTS 2.5 声纹克隆引擎 - 多语种语音合成（Bilibili）。

    代码源：本簇 indextts/（git 子模块,已迁入新系统树;indextts.infer_v2_5.IndexTTS2）
    支持双参考音频：spk_audio_prompt（声纹）+ emo_audio_prompt（语气）；按 ``lang`` 指定合成语种。

    下载模型权重（ModelScope,避 HF LFS stall）：
        modelscope download --model IndexTeam/IndexTTS-2.5 \\
            --local_dir checkpoints/indextts-2.5
    w2v-bert-2.0 / campplus / bigvgan 等辅助子模型由 infer_v2_5 首次加载时经
    ``ensure_models_available()`` 自动补下到 ``<model_dir>/hf_cache/``（ModelScope 源）。

    模型目录由 config.toml [models].models_dir + _MODEL_DIR 决定。
    """
    HEAVY_INFERENCE = True   # 载权重上 GPU:仅管线上下文可用(base 闸 + 纪律测试对拍)

    # 逐段回收保持基类默认(True):生产双卡并发跑上百任务验证过 True 稳定。曾误判
    # "并发 empty_cache 竞态"而关掉——真凶是 map_concurrent 跨线程传引擎致 current-device
    # 错卡(已在基类修:引擎在自己 worker 线程内加载)。empty_cache 只清空闲块不动在用显存。

    _MODEL_NAME = "IndexTTS"

    # 子模块根目录(包含 indextts/ Python 包)。
    # vendored 第三方模型库:git 子模块已迁入本簇(2026-07-16,与 bgutil 同法 git mv);
    # 按文件系统路径引用(sys.path 注入),模块相对定位(与 rife_hdv3 同法);
    # #9 切流时把子模块挂载点迁到新树,仅需改本常量。
    # CWD 相对(与 data/jobs、checkpoints、config.toml 同一惯例:系统从 repo 根运行)——
    # 不用 __file__.parents[N] 数层级,免得文件在包内挪位置就错位(曾踩)。
    _REPO_DIR = (Path(__file__).parent / "indextts").resolve()

    # 相对于 get_models_dir() 的模型权重目录（IndexTTS-2.5）
    _MODEL_DIR = "indextts-2.5"

    # 生成参数用 infer_v2_5 内建默认（repetition_penalty=10 / max_mel_tokens=1500 等,
    # 针对 2.5 调过）。旧 2.0 手调档（rep_penalty=5 / max_mel=1200 治其复读）已随 2.0 弃用。

    _NORMALIZER_MODEL = "qwen3.5:4b"

    # tn.processor 给每个 Normalizer 创建的 logger 名称，推理时产生大量 INFO 噪声
    _WETEXT_LOGGER_NAMES = ("wetext-zh_normalizer", "wetext-en_normalizer")

    # \b 把中文字符视为 \w，中文紧邻的缩写无法触发 word boundary；
    # 改用仅限 ASCII 字母的 lookaround，确保"去NBA打球"也能命中。
    _ACRONYM_RE = re.compile(r"(?<![A-Za-z])([A-Z]{2,})(?![A-Za-z])")
    _WETEXT_LOCK: threading.Lock = threading.Lock()

    @staticmethod
    def _expand_acronyms(text: str) -> str:
        """将独立全大写缩写拆成逐字母形式，例如 CIG → C I G。"""
        return IndexTTSEngine._ACRONYM_RE.sub(
            lambda m: " ".join(m.group(1)), text
        )

    @staticmethod
    @contextlib.contextmanager
    def _quiet_wetext_loggers():
        """临时静默 WETEXT 规范化日志，避免污染任务输出。

        tn/processor.py 的 build_fst() 在每次调用时会执行：
          logger.setLevel(logging.INFO)   ← 覆盖我们的 ERROR 设置
          logger.addHandler(StreamHandler(...))  ← 每次追加新 handler
        仅靠 setLevel 不够，需要挂 Filter 拦截所有记录。

        线程安全：多实例并发时每个实例各持独立 _block filter 对象，
        _WETEXT_LOCK 仅在 addFilter/removeFilter 的极短操作上持锁，
        不在 yield（推理期间）持锁，两路推理可真正并行。
        """

        class _Block(logging.Filter):
            def filter(self, record: logging.LogRecord) -> bool:
                return False

        _block = _Block()
        with IndexTTSEngine._WETEXT_LOCK:
            for name in IndexTTSEngine._WETEXT_LOGGER_NAMES:
                lg = logging.getLogger(name)
                lg.setLevel(logging.ERROR)
                lg.propagate = False
                lg.addFilter(_block)
        try:
            yield
        finally:
            with IndexTTSEngine._WETEXT_LOCK:
                for name in IndexTTSEngine._WETEXT_LOGGER_NAMES:
                    logging.getLogger(name).removeFilter(_block)

    def __init__(self, device_id: Optional[int] = None) -> None:
        super().__init__()
        self.model_name = self._MODEL_NAME
        if device_id is not None:
            self.device = f"cuda:{device_id}" if device_id >= 0 else "cpu"

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        import os
        import sys
        from ..base import models_dir as get_models_dir   # 权重根目录唯一源

        repo_root = str(self._REPO_DIR.absolute())
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)

        if not self._REPO_DIR.exists() or not (self._REPO_DIR / "indextts").exists():
            raise RuntimeError(
                "IndexTTS 子模块未初始化，请执行：\n"
                "  git submodule update --init src/engines/media/indextts"
            )

        model_dir = get_models_dir() / self._MODEL_DIR
        cfg_path = model_dir / "config.yaml"
        if not cfg_path.exists():
            raise FileNotFoundError(
                f"IndexTTS-2.5 模型未找到: {model_dir}\n"
                f"请下载模型权重（ModelScope,避 HF LFS stall）：\n"
                f"  modelscope download --model IndexTeam/IndexTTS-2.5 "
                f"--local_dir {model_dir}"
            )

        from indextts.infer_v2_5 import IndexTTS2  # type: ignore # noqa: PLC0415

        # infer_v2_5 在模块级把 HF_HUB_CACHE 设成相对路径（./checkpoints/hf_cache）,
        # 须在 import 后覆盖为绝对路径,免随 CWD 漂移。
        hf_cache = get_models_dir() / "hf_cache"
        hf_cache.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HUB_CACHE"] = str(hf_cache)

        # 首次加载:w2v-bert-2.0 / campplus / bigvgan 若缺,infer_v2_5 经
        # ensure_models_available() 自动补下到 model_dir/hf_cache（ModelScope 源）。
        with self._quiet_wetext_loggers():
            self.model = IndexTTS2(
                cfg_path=str(cfg_path),
                model_dir=str(model_dir),
                use_bf16=True,
                device=self.device,
            )

        self._model_source = str(cfg_path)
        self._model_cache_path = str(model_dir.resolve())


    def _trim_leading_silence(self, path: Path, top_db: float = 35.0) -> None:
        """裁掉句首静音(对称于 ``_trim_trailing_silence``)。

        IndexTTS 生成常在句首留 ~0.3s 静音;不裁则:① 配音整体后移,与字幕/画面失同步;
        ② S06 对齐把这段死气当有效时长,虚增 r=tts/src → 逼出多余视频变速/RIFE。
        留 30ms 余量,避免切掉起音的软起始。在 ``_add_breath_sound`` 之前调用,不动呼吸声。
        """
        audio, sr = torchaudio.load(str(path))
        frame_len = max(1, int(sr * 0.01))  # 10ms frames
        n_frames = audio.shape[1] // frame_len
        if n_frames == 0:
            return

        frames = audio[:, :n_frames * frame_len].reshape(audio.shape[0], n_frames, frame_len)
        rms = frames.float().pow(2).mean(dim=-1).sqrt().max(dim=0).values  # [n_frames]

        ref = rms.max().item()
        if ref == 0:
            return

        threshold = ref * (10 ** (-top_db / 20))
        nonsilent = (rms > threshold).nonzero(as_tuple=False)
        if len(nonsilent) == 0:
            return

        first_frame = nonsilent[0].item()
        start = max(first_frame - 3, 0) * frame_len  # 30ms buffer
        if start <= 0:
            return

        torchaudio.save(str(path), audio[:, start:], sr)

    def _trim_trailing_silence(self, path: Path, top_db: float = 35.0) -> None:
        """Trim trailing silence from audio file in-place."""
        audio, sr = torchaudio.load(str(path))
        frame_len = max(1, int(sr * 0.01))  # 10ms frames
        n_frames = audio.shape[1] // frame_len
        if n_frames == 0:
            return

        frames = audio[:, :n_frames * frame_len].reshape(audio.shape[0], n_frames, frame_len)
        rms = frames.float().pow(2).mean(dim=-1).sqrt().max(dim=0).values  # [n_frames]

        ref = rms.max().item()
        if ref == 0:
            return

        threshold = ref * (10 ** (-top_db / 20))
        nonsilent = (rms > threshold).nonzero(as_tuple=False)
        if len(nonsilent) == 0:
            return

        last_frame = nonsilent[-1].item()
        keep = min((last_frame + 5) * frame_len, audio.shape[1])  # 50ms buffer
        if keep >= audio.shape[1]:
            return

        torchaudio.save(str(path), audio[:, :keep], sr)

    def _trim_trailing_noise(
        self,
        path: Path,
        zcr_thresh: float = 0.55,
        jag_thresh: float = 1.10,
        sil_rel: float = 0.06,
        frame_ms: float = 20.0,
        max_run_s: float = 0.40,
    ) -> None:
        """裁掉 BigVGAN 声码器在话尾概率性"幻觉"出的高频噪声爆发。

        噪声爆发是「最后一段非静音 run」、前隔静音谷（语音→静音→噪声），
        且该 run 是近 Nyquist 满幅锯齿。两个自校准/无量纲判据（与音量无关，泛化稳）：
          - 过零率 ZCR：噪声 0.607-0.651，正常语音 ≤ 0.580（咝音再尖也 < 0.6）
          - 锯齿度 jag = mean(|Δ|)/RMS：噪声 ≥ 1.25，正常语音 ≤ 0.88
            （分子分母同步缩放→不依赖响度，安静的噪声尾也能抓到）
        双门(ZCR>zcr_thresh 且 jag>jag_thresh)区分。在静音谷处切断：
        零语音损失、零交叉无咔哒。无尾部噪声时直接返回。
        """
        import numpy as np

        audio, sr = torchaudio.load(str(path))
        mono = audio.float().mean(dim=0).numpy()
        n = mono.shape[0]
        fl = max(1, int(sr * frame_ms / 1000.0))
        nf = n // fl
        if nf < 3:
            return

        frames = mono[: nf * fl].reshape(nf, fl)
        rms = np.sqrt((frames ** 2).mean(axis=1))

        ref = float(rms.max())
        if ref <= 0:
            return
        sil = max(0.012, ref * sil_rel)

        silent = rms < sil
        nonsil = np.where(~silent)[0]
        if len(nonsil) == 0:
            return
        last = int(nonsil[-1])

        # 末段非静音 run [r_start, last]，必须前隔静音谷
        r_start = last
        while r_start - 1 >= 0 and not silent[r_start - 1]:
            r_start -= 1
        if r_start == 0:
            return

        run = mono[r_start * fl : (last + 1) * fl]
        if run.shape[0] < 4:
            return
        run_rms = float(np.sqrt((run ** 2).mean()))
        if run_rms <= 0:
            return
        run_jag = float(np.abs(np.diff(run)).mean() / run_rms)   # 自校准锯齿度
        run_zcr = float((np.abs(np.diff(np.sign(run))) > 0).mean())
        run_dur = run.shape[0] / sr
        # 双门 + 时长上限（噪声爆发短，正常尾词长则放过）
        if run_zcr < zcr_thresh or run_jag < jag_thresh or run_dur > max_run_s:
            return

        keep = max(fl, min(r_start * fl, n))
        if keep >= n:
            return

        out = audio[:, :keep].clone()
        # 末 5ms 淡出，杜绝切口残留咔哒
        fade = min(int(sr * 0.005), keep // 2)
        if fade > 0:
            ramp = torch.linspace(1.0, 0.0, fade, dtype=out.dtype)
            out[:, -fade:] *= ramp

        torchaudio.save(str(path), out, sr)
        logger.info(
            "TTS 段尾噪声裁剪：%.2fs → %.2fs（切于静音谷 %.2fs）",
            n / sr, keep / sr, r_start * fl / sr, layer="ENGINES",
        )

    @staticmethod
    def _detect_elongation(audio: "np.ndarray", sr: int) -> float:
        """检测音频中拉长音（TTS 模型卡住复现同一梅尔帧）的帧占比。

        声学依据：拉长音在 MFCC 空间表现为相邻有声帧高度自相似
        （cosine similarity > 0.97），且连续持续 > 200ms。
        正常语音即使强调停顿，相邻帧也存在自然漂移，不会触发此条件。

        Returns:
            elongated_ratio: 拉长音帧占总有声帧的比例，范围 [0, 1]。
        """
        import numpy as np
        import librosa

        if len(audio) < sr * 0.1:
            return 0.0

        mono = audio.mean(axis=1) if audio.ndim > 1 else audio
        mono = mono.astype(np.float32)

        hop = int(sr * 0.010)   # 10ms
        n_fft = int(sr * 0.025) # 25ms

        mfcc = librosa.feature.mfcc(y=mono, sr=sr, n_mfcc=13,
                                     n_fft=n_fft, hop_length=hop)
        rms = librosa.feature.rms(y=mono, frame_length=n_fft,
                                   hop_length=hop)[0]

        voiced_thresh = rms.max() * 0.05  # 峰值 5% 以下视为静音，排除
        norms = np.linalg.norm(mfcc, axis=0)
        norms[norms < 1e-8] = 1.0
        mfcc_n = mfcc / norms[None, :]
        # 相邻帧余弦相似度，长度 = n_frames - 1
        sim = (mfcc_n[:, :-1] * mfcc_n[:, 1:]).sum(axis=0)

        is_voiced = rms[1:] > voiced_thresh  # 对齐 sim
        # 阈值 0.998：区分"模型卡帧（几乎完全相同）"vs"正常音节内部高相似度"。
        # 中文声调语音同一音节内 sim 通常 0.95–0.99，0.997+ 才是真正卡死的帧。
        is_frozen = (sim > 0.998) & is_voiced

        # 最短拉长音区段 500ms：单个正常汉语音节持续时间约 150–300ms，
        # 真实卡帧通常 > 500ms，以此区分正常发音停顿与模型缺陷。
        min_frames = max(1, int(0.500 / 0.010))
        total_voiced = max(1, int(is_voiced.sum()))

        # 用差分找连续区段的起止点，避免 Python 循环
        padded = np.concatenate([[False], is_frozen, [False]])
        diff = np.diff(padded.astype(np.int8))
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]
        lengths = ends - starts
        total_frozen = int(lengths[lengths >= min_frames].sum())

        return total_frozen / total_voiced

    def _correct_speech_rate(self, path: Path, text: str) -> None:  # noqa: ARG002
        """若检测到 TTS 拉长音错误，用 atempo 压缩掉多余的静止帧。

        检测：超过 35% 的有声帧被判定为"拉长音区段"（MFCC 帧间高相似度）。
        压缩比 = 1 / (1 - elongated_ratio × 0.9)，把静止帧压到约 10%。
        不针对语速做任何对齐，只消除 TTS 生成错误。
        """
        import subprocess
        import shutil
        import numpy as np

        audio_data, sr = sf.read(str(path))
        elongated_ratio = self._detect_elongation(audio_data, sr)

        if elongated_ratio < 0.35:  # 35% 以下视为正常，经验阈值，过于严格可能误伤正常语速较慢的段落
            return

        # 将拉长帧压缩到 10%（0.9 系数），保留少量自然延音
        ratio = min(1.0 / max(0.01, 1.0 - elongated_ratio * 0.9), 3.0)
        actual = len(audio_data) / sr  # shape[0] = samples，对 1D/2D 均适用
        logger.info(
            "TTS 拉长音：静止帧占比 %.0f%%，压缩 %.2fx（%.2fs → %.2fs）",
            elongated_ratio * 100, ratio, actual, actual / ratio, layer="ENGINES",
        )

        if ratio <= 2.0:
            atempo_filter = f"atempo={ratio:.4f}"
        else:
            a = ratio ** 0.5
            atempo_filter = f"atempo={a:.4f},atempo={ratio / a:.4f}"

        tmp = path.with_suffix(".atempo.wav")
        result = subprocess.run(
            ["ffmpeg", "-y", "-i", str(path),
             "-filter:a", atempo_filter, "-ar", str(sr), str(tmp)],
            capture_output=True,
        )
        if result.returncode != 0:
            logger.warning("atempo 修正失败，保留原始音频", layer="ENGINES")
            tmp.unlink(missing_ok=True)
            return

        shutil.move(str(tmp), str(path))

    def _infer_impl(
        self,
        text: str,
        reference_audio: Path,
        output_dir: Path | None = None,
        emotion_audio: Path | None = None,
        emo_alpha: float = 1.0,
        lang: str = "zh",
        **_kwargs,
    ) -> dict:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Text input cannot be empty")

        text = self._expand_acronyms(text)

        ref_path = Path(reference_audio)
        if not ref_path.exists():
            raise FileNotFoundError(f"Reference audio not found: {ref_path}")

        output_path = Path(output_dir) if output_dir else Path("./output_tts.wav")
        if output_path.is_dir() or not output_path.suffix:
            output_path = output_path / "output_tts.wav"
        output_path.parent.mkdir(parents=True, exist_ok=True)

        emo_path = None
        if emotion_audio:
            emo_p = Path(emotion_audio)
            if emo_p.exists():
                try:
                    info = sf.info(str(emo_p))
                    if info.duration >= 0.3:
                        emo_path = str(emo_p)
                except Exception:
                    pass

        self._infer_progress_hint = "GPT 推理"
        with self._quiet_wetext_loggers():
            self.model.infer(
                spk_audio_prompt=str(ref_path),
                text=text,
                output_path=str(output_path),
                lang=lang,
                emo_audio_prompt=emo_path,
                emo_alpha=emo_alpha if emo_path else 1.0,
            )

        self._infer_progress_hint = "修整静音"
        self._trim_leading_silence(output_path)
        self._trim_trailing_silence(output_path)
        self._trim_trailing_noise(output_path)
        self._infer_progress_hint = "语速校正"
        self._correct_speech_rate(output_path, text)

        audio_data, sr = sf.read(str(output_path))
        has_breath = len(audio_data) / sr >= 1.5
        if has_breath:
            self._infer_progress_hint = "呼吸声"
            self._add_breath_sound(output_path, sr)
            audio_data, sr = sf.read(str(output_path))

        duration = len(audio_data) / sr # 精确到小数点后三位，避免后续 ffmpeg 定位时误差累积导致字幕对齐问题
        return {"path": str(output_path), "duration": duration, "has_breath": has_breath}

    @staticmethod
    def _add_breath_sound(path: Path, sr: int) -> None:
        """在 TTS 音频前拼接约 65ms 合成呼吸声。

        用 anoisesrc 粉噪经 180–4500 Hz 带通滤波模拟气流频谱，约 -43 dBFS，
        仅对 ≥ 1.5s 的段落启用（短感叹词不加）。
        呼吸声包含在返回的 duration 内，后续 adelay 定位时整体前移 65ms
        使呼吸落在上一个 gap 尾部，语音主体对齐字幕起点。
        """
        import subprocess
        import shutil

        tmp = path.with_suffix(".breath.wav")
        r = subprocess.run([
            "ffmpeg", "-y",
            "-f", "lavfi",
            "-i", f"anoisesrc=d=0.065:c=pink:amplitude=0.006:r={sr}",
            "-i", str(path),
            "-filter_complex",
            "[0:a]highpass=f=180,lowpass=f=4500,"
            "afade=t=in:st=0:d=0.008,afade=t=out:st=0.050:d=0.015[b];"
            "[b][1:a]concat=n=2:v=0:a=1[out]",
            "-map", "[out]", "-acodec", "pcm_s16le", str(tmp),
        ], capture_output=True)
        if r.returncode != 0:
            tmp.unlink(missing_ok=True)
            return
        shutil.move(str(tmp), str(path))

    def _release_resources(self) -> None:
        # getattr 兜底:__init__ 若在 super().__init__() 前抛错,self.model 未设,
        # __del__→release→此处不能因 AttributeError 再抛(否则 __del__ 噪音刷屏)。
        if getattr(self, "model", None) is not None:
            del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()