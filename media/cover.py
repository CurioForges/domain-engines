"""CoverEngine:封面本地化(提取文案 → 生成结构化标题 → FireRed 擦原文+自由排版)。
(自 src/engines/cover_engine.py 移植,业务逻辑零改动,仅换 logger/base/子引擎 import。)

**只需传入一张原始封面**(+ 可选视频简介/ASR 上下文),自动:
  ① PaddleOCR 提取封面英文文案;
  ② 文本 LLM(qwen 27b)综合「封面文案 + 视频简介 + 口播内容」→ 结构化中文标题 {主标题, 副标题, 辅助文本};
  ③ FireRedEditEngine:移除原封面文字 + 重构为各画幅 + 自由排版加入主/副/辅中文标题 → 4 比例成品。

为何不逐字直译(见 docs/cover-localization.md):逐字直译出的孤立短词(如"建模""角色")FireRed 会渲糊
("建建");由 27b 综合生成连贯的主/副/辅标题,再让 FireRed 自由排版,文字更稳、版面更像真封面。
图像部分全程 FireRed 8 步 + cfg=2(生产实测更稳,文字少乱码)。

依赖:PaddleOCREngine + LLMGeneralEngine(ollama 27b)+ FireRedEditEngine(双卡 GGUF)。
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from atelier_runtime import logger
from ..base import BaseModel
from ..llm.llm_base import configured_model

# (key, (W, H)=封面输出尺寸, 文件名后缀)
_RATIOS: list[tuple[str, tuple[int, int], str]] = [
    ("16:9", (1280, 720), ""),
    ("4:3", (960, 720), "_4_3"),
    ("1:1", (720, 720), "_1_1"),
    ("3:4", (540, 720), "_3_4"),
]
_RATIO_LABELS = {"16:9": "横版16:9", "4:3": "横版4:3", "1:1": "正方形1:1", "3:4": "竖版3:4"}
_MIN_CONF = 0.6           # OCR 置信度下限(仅滤明显噪声)
_VISION = "gemma4:12b"    # 乱码校验用的视觉模型
_SEEDS = (0, 1)           # 生成 + 乱码重试用的种子序列(最多 2 次尝试:初试+重试一次)
_DUP_SIM = 0.6            # OCR 文本近重复阈值:任意两行字符相似度≥此值→判定叠印乱码
_TITLE_MIN = 0.9         # 主标题字符覆盖率下限:OCR 读出的主标题覆盖率<此值→判定主标题有错字/缺字
# 四维质量评分权重(按重要性排序、归一化和=1):每维通过得满权重,总分≥_Q_PASS 即通过。
# 阈值 0.8(含边界):错字(0.6)/裁切(0.7)独败即重试;重复(0.8)/视觉(0.9)独败宽容放行
_Q_WEIGHTS = {"错字": 0.4, "裁切": 0.3, "重复": 0.2, "视觉": 0.1}
_Q_PASS = 0.8


class CoverEngine(BaseModel):
    """封面本地化：读取原始封面、提取文字、生成主副标题，输出四种比例的封面。
    
    接口地址：engines.CoverEngine
    
    输入（data 为 JSON 对象）：
      init：构造参数对象，可省略。
      kwargs：推理参数对象，按下方参数填写。
      args：位置参数数组，可省略；与 kwargs 对应同一套推理参数，不重复填写。
    
    构造参数（data.init）：
      vision_model：str；可省略，默认 ''。
    
    构造说明：
    vision_model:乱码校验视觉模型。显式参数 > engines_settings 自读 > 类默认 _VISION。
    
    推理参数（data.kwargs）：
      input_data：str | Path；必填。
      output：str | Path | None；可省略，默认 None。
      context：str；可省略，默认 ''。
      可接收额外关键字参数，具体行为见本引擎说明。
    
    参数与结果说明：
    原始封面 → 4 比例本地化封面。返回 {"outputs": {ratio: Path}, "output": Path(16:9), "title": str}。
    
    input_data:必需的原始封面;context:可选视频简介+ASR(让标题贴合内容);**_ignored 吞历史多余参数。
    
    返回值：
      dict[str, Any]
      普通值直接返回；图像、数组和张量返回引擎域文件引用，可传给后续引擎还原。
    
    执行约定：
      本域内串行完成加载、推理和资源释放；失败返回 execution_failed。
      call_id 可选，用于业务调用去重与取消；不传时采用内核 message_id。
      job_id、attempt、step 为可选审计字段。模型依赖与权重在实际调用时检查。
    """

    HEAVY_INFERENCE = True         # 内部按需起 OCR / 视觉模型 / TextErase / 文本编码 / FireRed 多个重引擎
    MULTI_STAGE = True             # 多阶段编排:各阶段自己占卡;不可复制、不接受批量
    VRAM_GB = 0.0                  # 自身不载权重
    DEPRECATED = "封面链路已由 ImageGenEngine 承担；保留为多阶段编排参考实现，新管线不要再用"
    ENV = 'hf4-media'

    _RECLAIM_AFTER_INFER = False   # 子引擎各自 with 生命周期内已回收

    def __init__(self, vision_model: str = "") -> None:
        """vision_model:乱码校验视觉模型。显式参数 > engines_settings 自读 > 类默认 _VISION。"""
        super().__init__()
        self._vision = vision_model or configured_model("vision_model", _VISION)

    def _load_impl(self, device_id: str | None = None) -> None:
        self.model = "cover"
        self._model_source = "composite(ocr+llm+firered)"

    # ── ① 提取封面文案 ────────────────────────────────────────────────────────
    @staticmethod
    def _extract(raw: Path) -> str:
        from .paddle_ocr import PaddleOCREngine
        regions: list[dict] = []
        with PaddleOCREngine() as ocr:
            regions = ocr.infer(raw).get("regions", [])
        kept = [r for r in regions if r.get("confidence", 0) >= _MIN_CONF]
        kept.sort(key=lambda r: r["bbox"]["y1"])
        return " ".join(r["text"] for r in kept).strip()

    # ── ①' 视觉模型提取原封面画面风格(供 27b 定风格锚点,使风格忠于原图而非凭空猜)─────
    def _describe_cover(self, raw: Path) -> str:
        """视觉模型描述原封面的视觉设计风格(主色/氛围/主体/装饰繁简),给 27b 定风格锚点。失败返回空串。"""
        import base64
        import io
        from PIL import Image
        from ..llm.llm_general import LLMGeneralEngine
        try:
            buf = io.BytesIO()
            Image.open(raw).convert("RGB").save(buf, "JPEG", quality=85)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            prompt = ("用一两句话描述这张视频封面的**视觉设计风格**:主色调、整体氛围/调性、"
                      "主体是什么、装饰繁简程度。**只描述视觉风格,不要读其中的文字内容**。")
            with LLMGeneralEngine(model=self._vision) as vlm:
                return str(vlm.infer(prompt=prompt, images=[b64]) or "").strip()
        except Exception as exc:  # noqa: BLE001
            logger.warning("CoverEngine: 画面风格提取失败,风格锚点将仅据主题 err=%s", exc,
                           layer="ENGINES", component="CoverEngine")
            return ""
        return ""

    # ── ② 27b 综合生成结构化中文标题 ───────────────────────────────────────────
    @staticmethod
    def _gen_title(cover_text: str, context: str = "", visual: str = "") -> dict[str, str]:
        from ..llm.llm_general import LLMGeneralEngine
        default = {"main": cover_text, "sub": "", "aux": "", "style": ""}
        prompt = (
            "你是视频封面文案策划。请据以下信息为**中文封面**拟定标题文案与统一风格:\n"
            f"- 原封面文字:{cover_text}\n"
            f"- 视频简介:{context.strip()[:1200] or '(无)'}\n"
            f"- 原封面画面风格:{visual.strip()[:400] or '(无)'}\n\n"
            "产出(贴合视频主题、吸睛、口语化、避免生硬直译):\n"
            "main=主标题(最核心最吸睛,≤8字);sub=副标题(补充说明,≤10字,可空);"
            "aux=辅助文本(点缀/标签/平台/系列号等,≤6字,可空);"
            "style=封面整体视觉风格基调(一句话,**简洁克制**:**沿用上面「原封面画面风格」的调性与主色**,"
            "只给风格基调 + 1 个主色调,以干净、易读、专业为先,**不要堆砌装饰元素或特效**,如「简洁科技风,主色蓝白」)。\n"
            '只输出 JSON,不要解释:{"main":"..","sub":"..","aux":"..","style":".."}'
        )
        try:
            out = ""
            with LLMGeneralEngine() as llm:
                out = str(llm.infer(prompt=prompt) or "")
            m = re.search(r"\{.*\}", out, re.S)
            d = json.loads(m.group(0)) if m else {}
            main = str(d.get("main", "")).strip() or cover_text
            return {"main": main, "sub": str(d.get("sub", "")).strip(),
                    "aux": str(d.get("aux", "")).strip(), "style": str(d.get("style", "")).strip()}
        except Exception as exc:  # noqa: BLE001
            logger.warning("CoverEngine: 标题生成失败,回退原文 err=%s", exc,
                           layer="ENGINES", component="CoverEngine")
            return default

    # ── ②' Kontext 抹字得干净底(供 FireRed 只排版、不再兼擦字)────────────────────
    def _erase_text(self, raw: Path):
        """Kontext(int4)抹掉原封面文字 → 干净底 PIL。失败返回 None(回退原图,FireRed 兼擦字)。

        干净底交给 FireRed 后,擦字负担卸掉、只需重构+排中文标题,叠印/乱码显著减少
        (繁忙截图型封面仍受抹字物理极限影响,见 docs/cover-localization.md)。
        """
        from .text_erase import TextEraseEngine
        try:
            with TextEraseEngine() as te:
                plate = te.infer(input_data=str(raw))["image"]
                logger.info("CoverEngine: 抹字得干净底 %dx%d", plate.width, plate.height,
                            layer="ENGINES", component="CoverEngine")
                return plate
        except Exception as exc:  # noqa: BLE001
            logger.warning("CoverEngine: 抹字失败,回退原图(FireRed 兼擦字)err=%s", exc,
                           layer="ENGINES", component="CoverEngine")
            return None

    # ── ③ FireRed 指令:重构 + 自由排版主/副/辅(erased=已抹字干净底则不再要求擦原文)──
    @staticmethod
    def _instruction(title: dict[str, str], ratio_label: str, erased: bool = False) -> str:
        parts = [f"主标题为 {title['main']}"]
        if title.get("sub"):
            parts.append(f"副标题为 {title['sub']}")
        if title.get("aux"):
            parts.append(f"辅助文本为 {title['aux']}")
        clause = ",".join(parts)
        style = title.get("style") or ""
        style_line = (f"整体视觉风格基调统一为:{style}(仅作背景与配色的整体基调,保持画面简洁);"
                      if style else "")
        # 抹字后干净底无原文可移,去掉"移除原文字"句(否则误导 FireRed 找字擦、可能伤画面);
        # 回退原图(未抹字)时才保留该句,由 FireRed 兼擦字。
        erase_clause = "" if erased else "移除画面中所有原有文字;"
        # 正向只写"要什么"(纯肯定)——否定项全交给 FireRed 的 _NEG 负向提示词。
        # 扩散模型不理解否定,正向里写"不得出现乱码/错字/染色/裁切/重叠"会把这些坏词
        # 喂进条件、反而诱发(粉色大象),且与负向自相冲突。见 docs/cover-localization.md。
        return (f"{erase_clause}将画面重新排布构图为{ratio_label}画幅:"
                "所有文字与画面主体完整落在画幅内,与画布边缘保留明显安全边距;"
                f"{style_line}"
                f"为这张封面设计中文标题排版——{clause};"
                "主标题超大最醒目、主次层次分明,版面干净克制、留白充足;"
                "少量色块或描边突出主标题;"
                "画面主体保持其原本颜色;"
                "每处文字与所在背景形成强烈对比、清晰可读"
                "(浅背景配深色字、深背景配浅色字,或给文字加对比色底块/描边);"
                "标题版式有设计感而简洁,文字清晰锐利、笔画完整、易读。")

    # ── ④ 视觉乱码校验(每比例)──────────────────────────────────────────────
    @staticmethod
    def _check(vlm: Any, image_path: Path, title: dict[str, str]) -> bool:
        """视觉模型判断封面文字有无乱码、语义是否通顺。True=合格;校验异常默认合格(不阻塞流程)。

        放宽标准:**不要求精确还原标题**——漏字/措辞不同都算合格;只查"渲染瑕疵"。
        关键:别问视觉模型"文字对不对/能不能读"——它会像 OCR 一样透过乱码把字脑补认出来而放行;
        改让它当**渲染质检员**,只看"有没有叠印/重影/重复行/笔画糊"这种视觉瑕疵,与识字解耦。
        """
        import base64
        import io
        from PIL import Image
        want = "、".join(t for t in (title["main"], title.get("sub", ""), title.get("aux", "")) if t)
        try:
            buf = io.BytesIO()
            Image.open(image_path).convert("RGB").save(buf, "JPEG", quality=85)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            prompt = ("你是封面印刷质检员,**只看文字的渲染质量,不要管文字内容对不对、也不要去读懂它、"
                      "更不要管有没有漏字**。请只检查图中文字有没有这些**渲染瑕疵**:"
                      "① 同一处文字叠印/出现两层/重影,或同样的字词重复印了一遍并错位叠在一起;"
                      "② 笔画断裂、粘连、扭曲变形、糊成一团;"
                      "③ 字符残缺不成形、像随机噪点堆出来的假字。"
                      "只要文字是干净清晰地渲染出来的(哪怕漏字、措辞不同、内容不完整),回答 OK;"
                      "只要存在上述任一渲染瑕疵,回答 BAD。只回答 OK 或 BAD。")
            out = str(vlm.infer(prompt=prompt, images=[b64]) or "").upper()
            return "BAD" not in out
        except Exception:  # noqa: BLE001
            return True

    # ── ④' OCR 校验:近重复(叠印)+ 主标题(错字)+ 贴边(裁切),共用一次 OCR ────────
    @staticmethod
    def _ocr_regions(ocr: Any, image_path: Path) -> list[dict]:
        """OCR 一次抠出文字区域(conf≥0.5、非空),**按阅读顺序(从上到下、从左到右)** 返回,
        供近重复(文本)、主标题校验(文本,顺序相关)与贴边裁切(bbox)三项共用。异常返回空。

        注意必须重排:引擎默认按【面积】排序,会把大标题的后半行排到前半行之前,导致主标题
        被拆成两行时拼接顺序错乱、错字校验误判;按 y(量化分行)+ x 重排为阅读顺序即可消除。
        **不按长度过滤**:主标题可能被排版拆出 2 字短行(如「木盒」),滤掉会让覆盖率虚低误判;
        短碎片对主标题拼接无害,叠印判断里再单独滤短(见 _is_dup)。
        """
        try:
            regions = [r for r in ocr.infer(Path(image_path)).get("regions", [])
                       if r.get("confidence", 0) >= 0.5 and str(r.get("text", "")).strip()]
            regions.sort(key=lambda r: (round(r["bbox"]["y1"] / 24), r["bbox"]["x1"]))
            return regions
        except Exception:  # noqa: BLE001
            return []

    @staticmethod
    def _edge_cut(regions: list[dict], size: tuple[int, int], margin: int = 4) -> bool:
        """任一文字框(≥2字)贴到画布边缘(±margin px)→ 判定内容被裁切(BAD)。

        FireRed 是编辑模型,倾向保留原像素布局:目标画幅比原图窄时,偶尔不按指令重构、
        而是把宽构图直接塞进窄画布,两侧文字被切在边上(bbox x1=0 / x2=W)。切了半个的字
        OCR 仍能认出、视觉模型也觉得干净,主标题/视觉两段都拦不住;贴边是裁切的几何铁证。
        """
        w, h = size
        for r in regions:
            if len(str(r.get("text", "")).strip()) < 2:
                continue
            b = r["bbox"]
            if b["x1"] <= margin or b["x2"] >= w - margin or b["y1"] <= margin or b["y2"] >= h - margin:
                return True
        return False

    @staticmethod
    def _is_dup(texts: list[str]) -> bool:
        """任意两行字符相似度≥_DUP_SIM → 叠印乱码(FireRed 把同一行渲两遍,OCR 过度检测抠成两条近重复)。

        视觉模型会"读穿"叠印脑补成通顺文本看不出来,此处用 OCR 的文本重复几何事实兜底。
        (如 "Blender建模水流程"≈"Blender建模流程"相似 0.96,而干净封面任意两行最高仅 ~0.25。)
        """
        import difflib
        cand = [t for t in texts if len(t) >= 3]   # 短碎片(≤2字)不参与叠印判断,避免噪声误判
        for i in range(len(cand)):
            for j in range(i + 1, len(cand)):
                if difflib.SequenceMatcher(None, cand[i], cand[j]).ratio() >= _DUP_SIM:
                    return True
        return False

    @staticmethod
    def _title_cov(texts: list[str], main: str) -> float:
        """主标题字符覆盖率(0~1):≥_TITLE_MIN 视为「错字」维度合格。

        干净渲染的错字 OCR 会如实读对(读穿只发生在糊烂像素上),故此处对错字可靠;
        只校主标题(最大最完整,避开副标题漏字的误报)。OCR 没读到任何文字时不判(返回 1,交给视觉段)。
        texts 已按阅读顺序排列(见 _ocr_regions):主标题被排版拆成多行时,拼接顺序仍与标题一致,
        有序 LCS 不会因拆行而误判——只有真·错字/缺字才会拉低覆盖率。
        """
        import difflib
        main = (main or "").strip()
        if len(main) < 2 or not texts:
            return 1.0
        full = "".join(texts)
        sm = difflib.SequenceMatcher(None, main, full)
        lcs = sum(b.size for b in sm.get_matching_blocks())
        return lcs / len(main)

    # 基准安全阈值:用其像素数作为「最大安全像素预算」,避免大画幅触发注意力 O(n²) OOM
    _BASE_SAFE_SIZE: tuple[int, int] = (1280, 720)   # → 预算 921600 像素

    @staticmethod
    def _img_size(size: tuple[int, int]) -> tuple[int, int]:
        """把目标尺寸缩成「预算内最大安全尺寸」:保持宽高比,总像素 ≤ 基准预算(1280×720=921600),
        宽高均向下取 8 的倍数(扩散模型/VAE 下采样要求)。让各画幅拿到相近且不 OOM 的分辨率。

        等比缩放到预算(输入小于预算会放大、大于会缩小,取预算内最大),再把宽高各向下取到 8 的倍数
        (只减不增 → 保证 ≤ 预算)。传入非法尺寸返回最小合法 (8, 8)。
        """
        import math
        w0, h0 = size
        if w0 <= 0 or h0 <= 0:
            return (8, 8)
        max_pixels = CoverEngine._BASE_SAFE_SIZE[0] * CoverEngine._BASE_SAFE_SIZE[1]
        scale = math.sqrt(max_pixels / (w0 * h0))
        w = max(8, int(w0 * scale) // 8 * 8)
        h = max(8, int(h0 * scale) // 8 * 8)
        return (w, h)

    # ── 推理入口(图必需;context 可选)─────────────────────────────────────────
    def _infer_impl(self, input_data: str | Path, output: str | Path | None = None,
                    context: str = "", **_ignored: Any) -> dict[str, Any]:
        """原始封面 → 4 比例本地化封面。返回 {"outputs": {ratio: Path}, "output": Path(16:9), "title": str}。

        input_data:必需的原始封面;context:可选视频简介+ASR(让标题贴合内容);**_ignored 吞历史多余参数。
        """
        from .cover_image import FireRedDiffuseEngine, QwenImageTextEncodeEngine
        from .cover_image._common import NEG
        from ..llm.llm_general import LLMGeneralEngine
        from .paddle_ocr import PaddleOCREngine

        raw = Path(input_data)
        if not raw.exists():
            raise FileNotFoundError(f"原始封面不存在: {raw}")
        primary = Path(output) if output else raw.with_stem(raw.stem + "_cover")
        primary.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()

        cover_text = self._extract(raw)                   # ① OCR 提取原文案
        visual = self._describe_cover(raw)                # ①' 视觉模型描述原图画面风格
        title = self._gen_title(cover_text, context, visual)  # ② 27b 据「文案+主题+画面」生成主/副/辅 + 风格锚点
        logger.info("CoverEngine: 文案=%s 画面=%s → 主=%s 副=%s 辅=%s 风格=%s", cover_text, visual[:60],
                    title["main"], title["sub"], title["aux"], title["style"],
                    layer="ENGINES", component="CoverEngine")

        # ②' 抹字:Kontext 抹掉原文字得干净底,FireRed 后续只排中文标题(不再兼擦字);失败回退原图
        plate = self._erase_text(raw)
        gen_src: Any = plate if plate is not None else str(raw)

        # ③ 生成 + ④ 四维加权质量评分重试(错字0.4/裁切0.3/重复0.2/视觉0.1,总分≥0.8 通过):
        #    OCR 主标题覆盖率→错字;文字框贴边→裁切;近重复行→叠印;视觉模型→糊烂/残缺/低对比。
        #    逐 seed 升级;FireRed/OCR/视觉模型分时加载省显存;各次推理用全新 generator 相互独立。
        #    某轮**所有**比例全败 = 系统性问题 → 跳过重试(见下 skip_retry),不空耗一整轮)
        outputs: dict[str, Any] = {}
        pending = {key: (wh, suffix) for key, wh, suffix in _RATIOS}   # 待生成/重试的比例
        for attempt, seed in enumerate(_SEEDS):
            if not pending:
                break
            # ③a 编码:bf16 全精度 TE 独占卡(文字条件不失真)→ 各比例 embeds;引擎退出即回收显存
            with QwenImageTextEncodeEngine() as te:
                embeds = {key: te.infer(
                    instruction=self._instruction(title, _RATIO_LABELS[key], erased=plate is not None),
                    image=gen_src, negative=NEG) for key in pending}
            # ③b 扩散:两卡各一 worker 并行(resident 单卡 Q4+vae tiling;各比例像素≤预算→单卡装得下)。
            #    map_concurrent 抢占式取比例、原序返回;各比例先在「预算内最大安全尺寸」生成再缩回目标画幅。
            from PIL import Image
            keys = list(pending.keys())
            items = [{"image": gen_src, "size": self._img_size(pending[k][0]),
                      "seed": seed, **embeds[k]} for k in keys]
            covers = FireRedDiffuseEngine.map_concurrent(items)
            for key, result in zip(keys, covers):
                cover = result["image"]
                (w, h), suffix = pending[key]
                if cover.size != (w, h):
                    cover = cover.resize((w, h), Image.Resampling.LANCZOS)
                out_path = primary.with_stem(primary.stem + suffix) if suffix else primary
                cover.save(out_path, "JPEG", quality=95)
                outputs[key] = out_path
            # 四维质量评分:段一 OCR 一次测「错字/裁切/重复」(CPU),段二视觉模型测「视觉」(GPU);
            # 每维通过得满权重(错字0.4>裁切0.3>重复0.2>视觉0.1),总分≥_Q_PASS 通过,否则换 seed 重试
            dims: dict[str, dict[str, bool]] = {}
            with PaddleOCREngine() as ocr:
                for key, ((w, h), _) in pending.items():
                    regions = self._ocr_regions(ocr, outputs[key])
                    lines = [str(r["text"]) for r in regions]
                    dims[key] = {
                        "错字": self._title_cov(lines, title["main"]) >= _TITLE_MIN,
                        "裁切": not self._edge_cut(regions, (w, h)),
                        "重复": not self._is_dup(lines),
                    }
            with LLMGeneralEngine(model=self._vision) as vlm:
                for key in pending:
                    dims[key]["视觉"] = self._check(vlm, outputs[key], title)
            bad = {key for key, d in dims.items()
                   if sum(_Q_WEIGHTS[k] for k, ok in d.items() if ok) < _Q_PASS}
            last = attempt >= len(_SEEDS) - 1
            # 本轮**所有**待生成比例都未过 → 系统性问题(底图/标题/抹字坏,非某比例的 seed 偶发),
            # 换 seed 重试也治不了 → 直接跳过重试、保留当前(省一整轮 TE+扩散+质检开销)。
            skip_retry = bool(bad) and bad == set(pending) and not last
            keep = last or skip_retry
            for key, d in dims.items():
                score = sum(_Q_WEIGHTS[k] for k, ok in d.items() if ok)
                detail = " ".join(f"{k}{'✓' if ok else '✗'}" for k, ok in d.items())
                if score >= _Q_PASS:
                    logger.info("CoverEngine: 质量评分 %s=%.2f 通过(seed=%d %s)", key, score, seed,
                                detail, layer="ENGINES", component="CoverEngine")
                else:
                    logger.info("CoverEngine: 质量评分 %s=%.2f 未过(seed=%d %s)%s", key, score, seed,
                                detail, "(保留当前)" if keep else "→ 重试",
                                layer="ENGINES", component="CoverEngine")
            if skip_retry:
                logger.info("CoverEngine: 本轮 %d 比例全部质检未过 → 判系统性问题、重试无效,跳过重试(保留当前)",
                            len(bad), layer="ENGINES", component="CoverEngine")
                break
            pending = {key: pending[key] for key in bad}

        zh_title = " ".join(t for t in (title["main"], title["sub"]) if t).strip()
        logger.info("CoverEngine: 完成 4 比例 标题=%s 总耗时=%.1fs", zh_title or "(无)",
                    time.monotonic() - t0, layer="ENGINES", component="CoverEngine")
        return {"outputs": outputs, "output": outputs["16:9"], "title": zh_title}
