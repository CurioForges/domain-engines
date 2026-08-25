from __future__ import annotations

import contextlib
import logging
import re
import threading
from pathlib import Path
from typing import Optional

import soundfile as sf
import torch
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

    # ── 跑飞护栏(内建):IndexTTS 偶发循环/退化,把一句吐成数十秒(实录 25 字→27s、35 字→60s)。
    # 按文本量估期望时长,实测远超即判跑飞并重试(采样随机,重试多能逃);阈值取"绝对下限 或 期望×倍率"
    # 取大——绝对下限避免短文本误判,倍率(2.5)只抓真跑飞、放过正常韵律波动(±50% 都算正常)。
    _TTS_CHARS_PER_SEC = 4.0      # 估算语速:CJK 字≈1 当量、拉丁词≈2.5 当量;每秒约 4 当量(保守含停顿)
    _TTS_RUNAWAY_MULT = 2.5       # 实际 > 期望×此 → 判跑飞
    _TTS_RUNAWAY_MIN = 8.0        # 跑飞判定绝对下限(秒):短于此不判(短文本估计不稳)
    _TTS_MAX_RETRY = 2           # 跑飞最多重试次数(仍跑飞则用最短的一次)

    @classmethod
    def _expected_dur(cls, text: str) -> float:
        """按文本量估**期望配音时长**(秒):CJK 字符各计 1 当量,拉丁单词各计 2.5 当量,除以语速。"""
        cjk = len(re.findall(r"[一-鿿぀-ヿ가-힣]", text))
        latin_words = len(re.findall(r"[A-Za-z]+", text))
        return (cjk + latin_words * 2.5) / cls._TTS_CHARS_PER_SEC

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
                use_bf16=False,   # FP32:mel 全程全精度生成,保 ≤11kHz 高频齿音/泛音细节(bf16 会压)
                device=self.device,
            )

        self._model_source = str(cfg_path)
        self._model_cache_path = str(model_dir.resolve())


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
        # 跑飞护栏:实际时长远超按文本量估的期望 → 判 IndexTTS 循环/退化,重试(采样随机);仍跑飞用最短一次。
        cap = max(self._TTS_RUNAWAY_MIN, self._expected_dur(text) * self._TTS_RUNAWAY_MULT)
        tmp = output_path.with_suffix(".try.wav")
        best_dur: float | None = None
        for attempt in range(self._TTS_MAX_RETRY + 1):
            with self._quiet_wetext_loggers():
                self.model.infer(
                    spk_audio_prompt=str(ref_path),
                    text=text,
                    output_path=str(tmp),
                    lang=lang,
                    emo_audio_prompt=emo_path,
                    emo_alpha=emo_alpha if emo_path else 0.8,
                    duration_factor=1
                )
            dur = len(sf.read(str(tmp))[0]) / sf.info(str(tmp)).samplerate
            if dur <= cap or best_dur is None or dur < best_dur:   # 合格 / 目前最短 → 存为产出
                tmp.replace(output_path)
                best_dur = dur
            else:
                tmp.unlink(missing_ok=True)
            if dur <= cap:
                break
            logger.warning("IndexTTS 跑飞:文本 %d 字 期望≈%.1fs 实 %.1fs(>门 %.1fs)→ 重试 %d/%d",
                           len(text), self._expected_dur(text), dur, cap, attempt + 1,
                           self._TTS_MAX_RETRY, layer="ENGINES")

        # 引擎只出裸合成音频——所有音频后处理(裁静音/裁尾噪/语速校正/呼吸声)已移除。
        return {"path": str(output_path), "duration": float(best_dur or 0.0)}

    def _release_resources(self) -> None:
        # getattr 兜底:__init__ 若在 super().__init__() 前抛错,self.model 未设,
        # __del__→release→此处不能因 AttributeError 再抛(否则 __del__ 噪音刷屏)。
        if getattr(self, "model", None) is not None:
            del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()