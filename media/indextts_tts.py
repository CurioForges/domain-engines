from __future__ import annotations

import contextlib
import logging
import re
import threading
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

from ..base import BaseModel, load_local_first


def _ensure_unidic_dict() -> None:
    """日语 G2P(fugashi)依赖的 full unidic 词典缺失时自动补下。

    melotts 硬依赖 ``unidic==1.1.0``(会 shadow 掉自带词典的 unidic-lite),而 unidic pip
    包只带代码不带词典,须 ``python -m unidic download``(约 526MB)——否则 fugashi.Tagger()
    找不到 mecabrc 直接崩(MeCab 初始化失败)。已就绪秒跳过;一次性落 venv,后续调用/其他
    推理子进程复用。与 infer_v2_5 的 ``ensure_models_available()`` 同类"缺则自动补下"。"""
    try:
        import unidic  # noqa: PLC0415
    except ImportError:
        return  # 只装了 unidic-lite(自带词典)→ fugashi 直接可用,无需补
    import os  # noqa: PLC0415
    if os.path.exists(os.path.join(unidic.DICDIR, "mecabrc")):
        return  # 词典已就绪
    import subprocess  # noqa: PLC0415
    import sys  # noqa: PLC0415
    logger.info("unidic 词典缺失,自动补下(约 526MB,一次性;日语 G2P 依赖)…", extra={'layer': "ENGINES", 'component': "IndexTTS"})
    subprocess.run([sys.executable, "-m", "unidic", "download"], check=True)
    logger.info("unidic 词典补下完成 → %s", unidic.DICDIR, extra={'layer': "ENGINES", 'component': "IndexTTS"})


class IndexTTSEngine(BaseModel):
    """IndexTTS 2.5 声纹克隆引擎 - 多语种语音合成（Bilibili）。
    
    代码源：本簇 indextts/（git 子模块,已迁入新系统树;indextts.infer_v2_5.IndexTTS2）
    支持双参考音频：spk_audio_prompt（声纹）+ emo_audio_prompt（语气）；按 ``lang`` 指定合成语种。
    
    下载模型权重（ModelScope,避 HF LFS stall）：
        modelscope download --model IndexTeam/IndexTTS-2.5 \
            --local_dir checkpoints/indextts-2.5
    w2v-bert-2.0 / campplus / bigvgan 等辅助子模型由 infer_v2_5 首次加载时经
    ``ensure_models_available()`` 自动补下到 ``<model_dir>/hf_cache/``（ModelScope 源）。
    
    模型目录由 config.toml [models].models_dir + _MODEL_DIR 决定。
    
    接口地址：engines.IndexTTSEngine
    
    输入（data 为 JSON 对象）：
      init：构造参数对象，可省略。
      kwargs：推理参数对象，按下方参数填写。
      args：位置参数数组，可省略；与 kwargs 对应同一套推理参数，不重复填写。
    
    构造参数（data.init）：
      device_id：Optional[int]；可省略，默认 None。
    
    推理参数（data.kwargs）：
      text：str；必填。
      reference_audio：Path；必填。
      output_dir：Path | None；可省略，默认 None。
      emotion_audio：Path | None；可省略，默认 None。
      emo_alpha：float；可省略，默认 1.0。
      lang：str；可省略，默认 'zh'。
      duration_factor：float；可省略，默认 1.0。
      seed：int | None；可省略，默认 None。
      可接收额外关键字参数，具体行为见本引擎说明。
    
    返回值：
      dict
      普通值直接返回；图像、数组和张量返回引擎域文件引用，可传给后续引擎还原。
    
    执行约定：
      本域内串行完成加载、推理和资源释放；失败返回 execution_failed。
      call_id 可选，用于业务调用去重与取消；不传时采用内核 message_id。
      job_id、attempt、step 为可选审计字段。模型依赖与权重在实际调用时检查。
    """
    HEAVY_INFERENCE = True   # 载权重上 GPU:仅管线上下文可用(base 闸 + 纪律测试对拍)
    VRAM_GB = 10.0           # 实测 <10G(权重约 10.3G 磁盘,s2mel/bigvgan/wav2vec 组合加载);< 单卡容量
    # 专属依赖环境:子进程跑在 .venvs/indextts(上游 uv.lock 原样,见 requirements-indextts.txt),与主环境语音链解耦。
    # ⚠ 本模块顶层**不得 import 任何重依赖**(numpy/soundfile/torch 都算):spawn 子进程反序列化引擎类时会先 import
    # 本模块,这一步早于换 site-packages,顶层 import 的包会从**主环境**加载并钉死(实测:主环境 torch 2.5.1 抢先载入,
    # 子环境 torchaudio 2.8 报 undefined symbol)。重依赖一律在方法内 import。
    ENV = 'indextts'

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

    _WETEXT_LOCK: threading.Lock = threading.Lock()

    # ── 跑飞护栏(内建):IndexTTS 偶发循环/退化,把一句吐成数十秒(实录 25 字→27s、35 字→60s)。
    # 按文本量估期望时长,实测远超即判跑飞并重试(采样随机,重试多能逃);阈值取"绝对下限 或 期望×倍率"
    # 取大——绝对下限避免短文本误判,倍率(2.5)只抓真跑飞、放过正常韵律波动(±50% 都算正常)。
    _TTS_CHARS_PER_SEC = 4.0      # 估算语速:CJK 字≈1 当量、拉丁词≈2.5 当量;每秒约 4 当量(保守含停顿)
    _TTS_RUNAWAY_MULT = 2.5       # 实际 > 期望×此 → 判跑飞
    _TTS_RUNAWAY_MIN = 8.0        # 跑飞判定绝对下限(秒):短于此不判(短文本估计不稳)
    _TTS_MAX_RETRY = 2           # 跑飞最多重试次数(仍跑飞则用最短的一次)
    # ── 语速自检(内建):跑飞护栏只管"吐得太长",管不到"字都对、就是念得拖沓"。
    # 用音节核检测(media/speech_rate.py,De Jong & Wempe)量**发音速率**(扣除停顿),
    # 低于目标即按比例收紧 duration_factor 重合成。目标 4.0 音节/秒:实测真人声中位 4.06,
    # 低于 4 主观上已明显拖沓。**注意与 _TTS_CHARS_PER_SEC(4.0)无关**——那是按文本量估
    # 期望时长的粗口径(含停顿),这里是音频实测的纯发音速率,两者同值属巧合。
    _TTS_MIN_RATE = 4.0           # 目标发音速率(音节/秒),低于此触发重合成
    _TTS_RATE_MAX_FIX = 2         # 语速修正最多重合成次数(第一次丢情绪参考,之后按实测比例收紧 df;均不带情绪参考)
    # duration_factor 有 0.5 的硬下限(引擎侧),实测最慢的短句压到底仍只有 2.7–3.7 音节/秒、
    # 够不到目标 → 残差交给 ffmpeg 直接调总长(rubberband 保音高,与 S08 对齐用的同一条路径)。
    # **这是兜底不是主力**:生成层面压缩(df)音质优于事后变速,能用 df 解决的绝不走这里。
    # 下限 0.6:df 已承担大部分压缩,残差实测只需 0.67–0.92;压过 0.6(>1.67×)听感开始发飘,
    # 撞到即告警并只压到 0.6,不再追求达标(显式失败,不静默做出难听的东西)。
    _TTS_TEMPO_FLOOR = 0.6        # 事后变速的最短压缩比(相对原时长)
    # 首尾静音裁切:IndexTTS 常在句首留 ~0.3s 静音、偶发在结尾吐大段死静音(实录一句 7s 语音后拖 13s,骗过跑飞护栏)。
    # 只裁首尾**停顿**(engines ``pause_detect`` 音节路:无声核心 ≥ 本人音节周期),见 ``_trim_edge_silence``。
    _EDGE_FADE = 0.02             # 裁点淡入 / 淡出(秒),防硬切爆音
    # 大写缩写逐字母拆读:IndexTTS 全小写化,"CIG"→"cig" 会读成音节;拆成 "C I G"(空格字母)才逐字母读。
    # 默认拆所有 ≥2 连续大写(逐字母缩写占多数:CIG/NBA/USB/API/GPU…);_ACRONYM_KEEP 里**当单词读的缩写**
    # (NASA/COVID…)不拆——避免过切降质(当初整体删除即因无差别拆把这类也拆了;现改默认拆 + 白名单)。
    _ACRONYM_RE = re.compile(r"(?<![A-Za-z])([A-Z]{2,})(?![A-Za-z])")   # \b 把中文当 \w,故用 ASCII lookaround
    _ACRONYM_KEEP = frozenset({"NASA", "NATO", "COVID", "RADAR", "LASER", "SCUBA",
                               "UNESCO", "UNICEF", "OPEC", "ASCII"})

    @classmethod
    def _expected_dur(cls, text: str) -> float:
        """按文本量估**期望配音时长**(秒):CJK 字符各计 1 当量,拉丁单词各计 2.5 当量,除以语速。"""
        cjk = len(re.findall(r"[一-鿿぀-ヿ가-힣]", text))
        latin_words = len(re.findall(r"[A-Za-z]+", text))
        return (cjk + latin_words * 2.5) / cls._TTS_CHARS_PER_SEC

    @classmethod
    def _expand_acronyms(cls, text: str) -> str:
        """独立全大写缩写拆成逐字母(CIG→"C I G"),令 IndexTTS 逐字母读;当单词读的(_ACRONYM_KEEP)不拆。"""
        return cls._ACRONYM_RE.sub(
            lambda m: m.group(1) if m.group(1) in cls._ACRONYM_KEEP else " ".join(m.group(1)),
            text)

    @classmethod
    def _trim_edge_silence(cls, path: Path) -> None:
        """裁掉合成音频首尾的**停顿**(``pause_detect`` 音节路里触文件头 / 尾的那两段:无声核心 ≥ 本人音节周期,无阈值)。
        - 只认停顿、不认全部无声核心:最底层的界在整句响度上约 -17dB,首尾短于一个音节的核心常是弱起音 / 尾音衰减;
        - 首:裁到停顿止点——起音陡,止点前已是静音(10-06 生产配音实测裁点前 80ms 在 -35~-74dB);
        - 尾:停顿起点后**留一个本人音节周期**(节奏之内的部分归这个音节)再裁——衰减缓,停顿起点处还在 -8~-12dB、
          再过 40–80ms 才落到 -40dB;留一个周期后裁掉部分最响帧中位 -69dB(起点直接裁是 -21.5dB,10-06 实测 208 句);
        - 音节核不足两个(无从判断节奏,如单字短句)→ 不裁;整段无声不动(那是合成失败,留给调用方看)。
        失败跳过(裁切是优化,不该拖垮合成)。"""
        try:
            import numpy as np  # noqa: PLC0415 — ENV 引擎:重依赖方法内 import(见 ENV 注释)
            import soundfile as sf  # noqa: PLC0415
            from .pause_detect import detect_pauses  # noqa: PLC0415
            y, sr = sf.read(str(path), dtype="float32")
            dur = len(y) / sr
            p = detect_pauses(y, sr)
            if p.silent or p.syllable_period is None or not p.syllable:
                return
            a = p.syllable[0][1] if p.syllable[0][0] == 0.0 else 0.0
            b = p.syllable[-1][0] + p.syllable_period if p.syllable[-1][1] == dur else dur
            if b <= a or (a == 0.0 and b == dur):
                return
            out = y[int(round(a * sr)):int(round(b * sr))].copy()
            fade = min(int(cls._EDGE_FADE * sr), len(out) // 2)
            if fade > 1:
                ramp = np.linspace(0.0, 1.0, fade, dtype="float32")
                ramp = ramp[:, None] if out.ndim > 1 else ramp
                if a > 0.0:
                    out[:fade] *= ramp
                if b < dur:
                    out[-fade:] *= ramp[::-1]
            sf.write(str(path), out, sr)
            logger.info("IndexTTS 裁首尾静音:%.2fs → %.2fs(首 %.2fs / 尾 %.2fs)", dur, b - a, a, dur - b, extra={'layer': "ENGINES"})
        except Exception as exc:  # noqa: BLE001 — 裁切失败不影响合成产物
            logger.warning("IndexTTS 裁首尾静音失败(跳过)err=%s", exc, extra={'layer': "ENGINES"})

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

        from indextts.infer_v2_5 import IndexTTS2  # type: ignore # noqa: PLC0415

        # infer_v2_5 在模块级把 HF_HUB_CACHE 设成相对路径（./checkpoints/hf_cache）,
        # 须在 import 后覆盖为绝对路径,免随 CWD 漂移。
        hf_cache = get_models_dir() / "hf_cache"
        hf_cache.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HUB_CACHE"] = str(hf_cache)

        # 日语 G2P 词典(fugashi/unidic)缺失则自动补下——须在 IndexTTS2 构造前
        # (其 __init__ 建 JapaneseG2PProcessor → fugashi.Tagger(),缺词典即崩)。
        _ensure_unidic_dict()

        def _load():
            if not cfg_path.exists():
                raise FileNotFoundError(f"IndexTTS-2.5 主权重未找到: {cfg_path}")
            # 辅助模型由 infer_v2_5 的统一准备入口校验实际权重并补齐，
            # 在 GPU 模型创建前处理半成品目录；目录存在不代表模型已就绪。
            with self._quiet_wetext_loggers():
                return IndexTTS2(
                    cfg_path=str(cfg_path),
                    model_dir=str(model_dir),
                    use_bf16=False,   # FP32:mel 全程全精度生成,保 ≤11kHz 高频齿音/泛音细节(bf16 会压)
                    device=self.device,
                )

        def _fetch() -> None:
            # 主权重走 ModelScope(避 HF LFS stall;已有文件跳过);辅助模型由随后联网重载时自动补下
            from modelscope import snapshot_download  # noqa: PLC0415
            logger.info("IndexTTS-2.5 主权重经 ModelScope 下载 → %s", model_dir, extra={'layer': "ENGINES", 'component': "IndexTTS"})
            snapshot_download("IndexTeam/IndexTTS-2.5", local_dir=str(model_dir))

        self.model = load_local_first(_load, fetch=_fetch, desc="IndexTTS-2.5")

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
        duration_factor: float = 1.0,
        seed: int | None = None,
        output_path: Path | str | None = None,
        output_format: str | None = None,
        **_kwargs,
    ) -> dict:
        import soundfile as sf  # noqa: PLC0415 — ENV 引擎:重依赖方法内 import(见 ENV 注释)
        import torch  # noqa: PLC0415
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Text input cannot be empty")
        text = self._expand_acronyms(text)   # CIG→"C I G" 逐字母读(否则 IndexTTS 小写化成 "cig" 读音节)

        ref_path = Path(reference_audio)
        if not ref_path.exists():
            raise FileNotFoundError(f"Reference audio not found: {ref_path}")

        if output_path:
            target = Path(output_path)
        else:
            target = Path(output_dir) if output_dir else Path("./output_tts.wav")
            if target.is_dir() or not target.suffix:
                target = target / "output_tts.wav"
        target.parent.mkdir(parents=True, exist_ok=True)
        if output_format and str(output_format).lower() not in ("wav",):
            raise ValueError("IndexTTSEngine 只输出 wav")
        output_path = target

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

        # 语速控制:duration_factor 缩放 s2mel 目标 mel 长度(<1 加速/变短、>1 变慢/变长),
        # **合成时施加,非事后变速** → 音质优于 ffmpeg atempo。有效区间 0.5–2.0,越界夹住并告警。
        df = float(duration_factor)
        if not 0.5 <= df <= 2.0:
            logger.warning("IndexTTS duration_factor=%.3f 越界 → 夹到 [0.5,2.0]", df, extra={'layer': "ENGINES"})
            df = min(2.0, max(0.5, df))
        # seed:给定则设随机种(语速修正的跑飞段重掷、结果复现用);None=引擎自然随机(默认行为不变)。
        if seed is not None:
            torch.manual_seed(int(seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed))

        self._infer_progress_hint = "GPT 推理"
        synth = dict(ref=str(ref_path), text=text, lang=lang, emo=emo_path, alpha=emo_alpha)

        # ── 输出自检 ①:跑飞(太长)────────────────────────────────────────
        best_dur = self._synth_guarded(synth, df, output_path)

        # ── 输出自检 ②:语速太慢 ────────────────────────────────────────
        # 跑飞护栏只管"吐得太长",管不到"字都对、就是念得拖沓"。用音节核检测量**发音速率**
        # (扣除停顿,见 media/speech_rate.py),低于目标就重合成。
        # 为何是发音速率而非总语速:停顿多不该靠压语速去治(那会把话说快、停顿还在),
        # 二者需要不同处置,这里只管"念得慢"这一种。
        # 重合成**一律丢掉情绪参考**(用户 10-06 定):情绪参考是原声整单元截的,原声拖沓 / 带停顿时配音跟着慢
        # (c5829ad0 首句实测:情绪强度降到 0.4,初次合成反而更慢、df 收紧也压不动,只能靠事后变速)。
        # 第一次只丢情绪参考、df 不变(回到声线本身的语速);仍慢再按实测比例收紧 df。
        rate = self._measure_rate(output_path)
        plain = {**synth, "emo": None}
        for k in range(self._TTS_RATE_MAX_FIX):
            if rate <= 0 or rate >= self._TTS_MIN_RATE:
                break
            drop_emo = k == 0 and synth["emo"] is not None
            # df 缩放 mel 目标长度 → 时长近似按 df 等比缩放,故速率近似按 1/df 变化。
            # 要把 rate 拉到 MIN_RATE,需要的新 df = 当前 df × (rate / 目标)。
            new_df = df if drop_emo else max(0.5, df * (rate / self._TTS_MIN_RATE))
            if not drop_emo and new_df >= df - 1e-3:   # 已在下限 0.5,压不动了 —— 硬约束,不是失败
                logger.info("IndexTTS 语速 %.2f 音节/秒 低于目标 %.1f,但 duration_factor 已达下限 "
                            "0.5,无法再压(文本 %d 字)", rate, self._TTS_MIN_RATE, len(text), extra={'layer': "ENGINES"})
                break
            cand = output_path.with_suffix(".rate.wav")
            cand_dur = self._synth_guarded(plain, new_df, cand)
            cand_rate = self._measure_rate(cand)
            logger.info("IndexTTS 语速修正(%s):%.2f → %.2f 音节/秒(目标 %.1f)df %.3f→%.3f 文本 %d 字", "丢情绪参考" if drop_emo else "丢情绪参考 + 收紧 df", rate, cand_rate, self._TTS_MIN_RATE, df, new_df, len(text), extra={'layer': "ENGINES"})
            if cand_rate > rate:             # 只在**确实变快**时采纳,否则保留原take(重合成有随机性)
                cand.replace(output_path)
                best_dur, rate, df = cand_dur, cand_rate, new_df
            else:
                cand.unlink(missing_ok=True)
                if not drop_emo:             # df 收紧仍不变快 → 停;丢情绪参考没变快 → 还要试收紧 df
                    break

        # ── 输出自检 ③:df 压不动的残差,用 ffmpeg 直接调总长 ──────────────
        # 走到这里 = 重合成已尽力(df 触底或不再变快)仍偏慢。整条等比压缩:发音时长与总时长
        # 同比缩短 → 发音速率按 1/ratio 上升,不需要单独处理停顿。
        if 0 < rate < self._TTS_MIN_RATE and best_dur > 0:
            ratio = rate / self._TTS_MIN_RATE
            if ratio < self._TTS_TEMPO_FLOOR:
                logger.warning("IndexTTS 语速 %.2f 需压到 %.2f× 才达标,超出事后变速下限 %.2f → "
                               "只压到下限(文本 %d 字)", rate, ratio, self._TTS_TEMPO_FLOOR, len(text), extra={'layer': "ENGINES"})
                ratio = self._TTS_TEMPO_FLOOR
            best_dur = self._fit_duration(output_path, best_dur * ratio, rate)

        # 音频后处理只有**首尾静音裁切**(见 _trim_edge_silence,只裁首尾停顿);
        # 其余后处理(裁语速/呼吸声等)仍不做——引擎出接近裸的合成音频。
        return {"path": str(output_path), "duration": float(best_dur or 0.0)}

    def _fit_duration(self, path: Path, target_dur: float, rate_before: float) -> float:
        """rubberband 把 ``path`` 等比压到 target_dur(保音高),原地替换。返回实际时长。

        失败不抛:变速是兜底增强,坏了应保留原产出而不是让整句合成失败(原时长照常返回)。
        """
        import soundfile as sf  # noqa: PLC0415 — ENV 引擎:重依赖方法内 import(见 ENV 注释)
        from .ffmpeg_tools import FfmpegTools

        tmp = path.with_suffix(".fit.wav")
        try:
            FfmpegTools.fit_audio_duration(path, tmp, target_dur)
            tmp.replace(path)
            after = self._measure_rate(path)
            logger.info("IndexTTS 事后变速:%.2f → %.2f 音节/秒(目标 %.1f)时长 →%.2fs", rate_before, after, self._TTS_MIN_RATE, target_dur, extra={'layer': "ENGINES"})
            return float(target_dur)
        except Exception as exc:  # noqa: BLE001
            tmp.unlink(missing_ok=True)
            logger.warning("IndexTTS 事后变速失败,保留原产出:%s", exc, extra={'layer': "ENGINES"})
            return float(sf.info(str(path)).duration)

    def _synth_guarded(self, synth: dict, df: float, out_path: Path) -> float:
        """合成一次并过跑飞护栏(内部重试),产物落 ``out_path``,返回其时长(秒)。

        抽成方法是为了让语速自检能**用同一条路径**重合成——否则修正产出会绕过跑飞护栏,
        变成"治好了慢、放进来一个跑飞"(单一逻辑)。
        """
        import soundfile as sf  # noqa: PLC0415 — ENV 引擎:重依赖方法内 import(见 ENV 注释)
        cap = max(self._TTS_RUNAWAY_MIN, self._expected_dur(synth["text"]) * self._TTS_RUNAWAY_MULT)
        tmp = out_path.with_suffix(".try.wav")
        best: float | None = None
        for attempt in range(self._TTS_MAX_RETRY + 1):
            with self._quiet_wetext_loggers():
                self.model.infer(
                    spk_audio_prompt=synth["ref"],
                    text=synth["text"],
                    output_path=str(tmp),
                    lang=synth["lang"],
                    emo_audio_prompt=synth["emo"],
                    emo_alpha=synth["alpha"] if synth["emo"] else 0.8,
                    duration_factor=df,
                )
            self._trim_edge_silence(tmp)   # 先裁首尾静音 → dur 反映**有效语音**长度,跑飞护栏 / 语速自检不被静音骗
            dur = len(sf.read(str(tmp))[0]) / sf.info(str(tmp)).samplerate
            if dur <= cap or best is None or dur < best:   # 合格 / 目前最短 → 存为产出
                tmp.replace(out_path)
                best = dur
            else:
                tmp.unlink(missing_ok=True)
            if dur <= cap:
                break
            logger.warning("IndexTTS 跑飞:文本 %d 字 期望≈%.1fs 实 %.1fs(>门 %.1fs)→ 重试 %d/%d", len(synth["text"]), self._expected_dur(synth["text"]), dur, cap, attempt + 1, self._TTS_MAX_RETRY, extra={'layer': "ENGINES"})
        return float(best or 0.0)

    @staticmethod
    def _measure_rate(path: Path) -> float:
        """测该音频的发音速率(音节/秒,扣除停顿)。测不出返回 0.0(调用方据此跳过修正)。"""
        from .speech_rate import analyze_file
        try:
            return float(analyze_file(path).articulation_rate)
        except Exception as exc:  # noqa: BLE001 — 自检失败不该让合成失败,降级为"不修正"
            logger.warning("IndexTTS 语速自检失败,跳过修正:%s", exc, extra={'layer': "ENGINES"})
            return 0.0

    def _release_resources(self) -> None:
        # getattr 兜底:__init__ 若在 super().__init__() 前抛错,self.model 未设,
        # __del__→release→此处不能因 AttributeError 再抛(否则 __del__ 噪音刷屏)。
        if getattr(self, "model", None) is not None:
            del self.model
        import torch  # noqa: PLC0415 — ENV 引擎:重依赖方法内 import(见 ENV 注释)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()