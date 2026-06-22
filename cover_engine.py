"""CoverEngine：一次性产出全平台所需的多比例封面。

输出固定 4 个比例(高度统一 720px),并集覆盖全部发布平台的最佳封面:
- 16:9 (1280×720) — B站
- 4:3  (960×720)  — B站 / 小红书 / 快手 / 抖音
- 1:1  (720×720)  — 小红书 / 快手
- 3:4  (540×720)  — 小红书 / 视频号 / 快手 / 抖音

每个比例都在**它自己的画布**上独立识别位置并叠标题/徽章 —— 杜绝"在 16:9 上识别、
结果套到裁剪后的窄图"那类错位(历史 bug)。窄比例用**智能裁剪**(按主体对齐裁切窗口,
保主体、无黑边),而非死板居中或留白。
"""

from __future__ import annotations

import base64
import re
from pathlib import Path
from typing import Any

from PIL import Image as _PILImage, ImageDraw as _PILDraw, ImageFont as _PILFont

from .llm_base_engine import LLMBaseEngine
from src.common import logger


# ── 输出比例(高度统一 720)──────────────────────────────────────────────────
_REF_H = 720
# (key, ratio, 文件名后缀)；16:9 为主输出(无后缀),其余加后缀
_RATIOS: list[tuple[str, float, str]] = [
    ("16:9", 16 / 9, ""),
    ("4:3", 4 / 3, "_4_3"),
    ("1:1", 1.0, "_1_1"),
    ("3:4", 3 / 4, "_3_4"),
]

# ── 叠层位置定义(标题框 + 徽章；归一化坐标，左上原点)────────────────────────
# 左侧位置徽章在右上角；右侧位置徽章在左上角。徽章按原始像素、不缩放。
_BADGE_MARGIN = 0.04   # 徽章与图片边缘的间距(以图片高度为基准)

# 徽章只放四角(去掉左中/右中两个居中位:徽章浮在边中间不好看,且会与中部内容打架)。
# title_edge:标题条平直端距画面侧边的**固定像素**内缩(各比例一致、各角可单独调,不影响缩放)。
_POSITION_DEFS: list[dict[str, Any]] = [
    {"id": 0, "label": "左上", "title": [0.02, 0.08, 0.54, 0.28], "badge_side": "tr", "badge_vert": "top", "title_edge": 8},
    {"id": 1, "label": "左下", "title": [0.02, 0.55, 0.62, 0.74], "badge_side": "tr", "badge_vert": "bot", "title_edge": 8},
    {"id": 2, "label": "右上", "title": [0.46, 0.08, 0.98, 0.28], "badge_side": "tl", "badge_vert": "top", "title_edge": 8},
    {"id": 3, "label": "右下", "title": [0.38, 0.55, 0.98, 0.74], "badge_side": "tl", "badge_vert": "bot", "title_edge": 8},
]

_COLORS: list[dict[str, Any]] = [
    {"id": 0, "label": "金色", "frame": "frames-gold.png", "title": "title-gold.png"},
    {"id": 1, "label": "蓝色", "frame": "frames-blue.png", "title": "title-blue.png"},
    {"id": 2, "label": "红色", "frame": "frames-red.png", "title": "title-red.png"},
]

_ASSETS_DIR = Path(__file__).parent / "cover"
_BADGE_PATH = _ASSETS_DIR / "badge.png"

with _PILImage.open(_BADGE_PATH) as _b:
    _BADGE_W_PX, _BADGE_H_PX = _b.size  # 徽章原始像素尺寸，渲染时不缩放

_TITLE_CAP_PX    = 220   # 左侧箭头帽宽度（固定，不拉伸）
_TITLE_PX_PER_CHAR = 44  # 每字符估算像素宽（用于根据字数确定文字框宽度）
_TITLE_FONT_PATH = _ASSETS_DIR / "MiSans VF.ttf"
_TITLE_FONT_SIZE = 68    # 初始渲染字号（2× 目标大小），缩放到标题框时得到更清晰的效果

# 九宫格角区域尺寸（像素）：覆盖边框 + 角装饰，保证拉伸时角不变形
_FRAME_CORNER_W = 80
_FRAME_CORNER_H = 150

_CORNERS = [
    [0.00, 0.00, 0.06, 0.10],
    [0.94, 0.00, 1.00, 0.10],
    [0.00, 0.90, 0.06, 1.00],
    [0.94, 0.90, 1.00, 1.00],
]


# ── 几何工具 ────────────────────────────────────────────────────────────────
def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _box_overlap(a: list[float], b: list[float]) -> float:
    """两个归一化框的交集面积(都在 0–1 坐标系)。"""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    return (ix2 - ix1) * (iy2 - iy1)


def _resolve_positions(img_w: int, img_h: int) -> list[dict[str, Any]]:
    """把位置定义里的徽章锚点解析为该画布尺寸下的实际归一化框。"""
    margin_px = _BADGE_MARGIN * img_h
    bw = _BADGE_W_PX / img_w   # 归一化宽（原始像素，不缩放）
    bh = _BADGE_H_PX / img_h   # 归一化高
    xm = round(margin_px / img_w, 4)
    ym = round(margin_px / img_h, 4)

    badge_x = {
        "tr": (round(1.0 - xm - bw, 4), round(1.0 - xm, 4)),
        "tl": (xm, round(xm + bw, 4)),
    }
    badge_y1 = {
        "top": ym,
        "mid": round((1.0 - bh) / 2, 4),
        "bot": round(1.0 - ym - bh, 4),
    }

    positions = []
    for p in _POSITION_DEFS:
        x1, x2 = badge_x[p["badge_side"]]
        y1 = badge_y1[p["badge_vert"]]
        positions.append({
            "id": p["id"], "label": p["label"], "title": p["title"],
            "badge_side": p["badge_side"], "title_edge": p["title_edge"],
            "badge": [x1, y1, x2, round(y1 + bh, 4)],
        })
    return positions


def _fit_to_ratio(
    src: _PILImage.Image, ratio: float, focus: tuple[float, float],
) -> tuple[_PILImage.Image, "Any", int, int]:
    """智能裁剪到目标比例(高度 720):cover 缩放填满 + 按主体对齐裁切窗口,无黑边。

    返回 (画布, 坐标变换 tf, 画布宽, 画布高)。tf 把「源图归一化坐标」映射到「画布归一化坐标」,
    用于把源图上识别到的文字/主体框重映射到该裁剪画布上。
    """
    src_w, src_h = src.size
    target_h = _REF_H
    target_w = max(1, round(target_h * ratio))
    scale = max(target_w / src_w, target_h / src_h)   # cover：两个方向都铺满
    sw, sh = max(target_w, round(src_w * scale)), max(target_h, round(src_h * scale))
    scaled = src.resize((sw, sh), _PILImage.LANCZOS)

    fx, fy = focus
    crop_x = int(_clamp(fx * sw - target_w / 2, 0, sw - target_w))
    crop_y = int(_clamp(fy * sh - target_h / 2, 0, sh - target_h))
    canvas = scaled.crop((crop_x, crop_y, crop_x + target_w, crop_y + target_h))

    def tf(nx: float, ny: float) -> tuple[float, float]:
        return ((nx * sw - crop_x) / target_w, (ny * sh - crop_y) / target_h)

    return canvas, tf, target_w, target_h


def _remap_box(box: list[float], tf: "Any") -> list[float] | None:
    """把源图归一化框经 tf 映射到画布并裁到 0–1;映射后无面积返回 None。"""
    x1, y1 = tf(box[0], box[1])
    x2, y2 = tf(box[2], box[3])
    nx1, nx2 = _clamp(min(x1, x2), 0.0, 1.0), _clamp(max(x1, x2), 0.0, 1.0)
    ny1, ny2 = _clamp(min(y1, y2), 0.0, 1.0), _clamp(max(y1, y2), 0.0, 1.0)
    if nx2 <= nx1 or ny2 <= ny1:
        return None
    return [nx1, ny1, nx2, ny2]


def _choose_position(
    positions: list[dict[str, Any]],
    text_boxes: list[list[float]],
    subject: list[float] | None,
) -> int:
    """纯几何选位:叠层(标题+徽章)与文字框重叠惩罚最重、与主体次之,取总分最低者。

    返回**列表下标**(与具体 id 解耦,增删位置都不会越界)。取代旧的"让视觉模型回整数"。
    """
    _W_TEXT, _W_SUBJ = 3.0, 1.0
    best_idx, best_score = 0, float("inf")
    for i, p in enumerate(positions):
        score = 0.0
        for ov in (p["title"], p["badge"]):
            for tb in text_boxes:
                score += _W_TEXT * _box_overlap(ov, tb)
            if subject:
                score += _W_SUBJ * _box_overlap(ov, subject)
        if score < best_score:
            best_score, best_idx = score, i
    return best_idx


def _render_title_bar(
    cover: _PILImage.Image,
    title_text: str,
    position: dict[str, Any],
    img_w: int,
    img_h: int,
    right_side: bool,
    title_path: Path,
) -> None:
    """把(帽+文字)标题条合成到封面;若超出画布宽度则整体等比缩小(适配窄比例封面)。"""
    if not title_text:
        return
    _H_PAD = 18         # 文字与标题条端部的内边距
    _BODY_H = 65        # bar 主体高度(总高减底部凸起)
    _SOLID_H = 50       # 文字渲染区高度

    try:
        font = _PILFont.truetype(str(_TITLE_FONT_PATH), size=_TITLE_FONT_SIZE)
        try:
            font.set_variation_by_name("Bold")
        except Exception:
            pass
    except Exception:
        font = _PILFont.load_default()

    src = _PILImage.open(title_path).convert("RGBA")
    src_w, src_h = src.size

    # 文字渲染为透明图,按高度缩到 _SOLID_H(只缩不放)
    _probe = _PILDraw.Draw(_PILImage.new("RGBA", (1, 1)))
    bbox = _probe.textbbox((0, 0), title_text, font=font)
    raw_w, raw_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    text_img = _PILImage.new("RGBA", (max(1, raw_w), max(1, raw_h)), (0, 0, 0, 0))
    _PILDraw.Draw(text_img).text((-bbox[0], -bbox[1]), title_text,
                                 fill=(255, 255, 255, 255), font=font)
    if raw_h > _SOLID_H:
        scale = _SOLID_H / raw_h
        text_img = text_img.resize((max(1, int(raw_w * scale)), _SOLID_H), _PILImage.LANCZOS)
    text_w, text_h = text_img.size

    # 标题条整宽:帽排版宽(1/3)+ 文字 + 内边距
    title_w = _TITLE_CAP_PX // 3 + text_w + _H_PAD * 2

    # 组合层(帽 + body + 文字),文字在合成后再贴入 → 翻转时文字不被镜像
    bar = _PILImage.new("RGBA", (title_w, src_h), (0, 0, 0, 0))
    cap = src.crop((0, 0, _TITLE_CAP_PX, src_h))
    bar.paste(cap, (0, 0), cap)
    body_dst_w = title_w - _TITLE_CAP_PX
    if body_dst_w > 0:
        body = src.crop((_TITLE_CAP_PX, 0, src_w, src_h)).resize((body_dst_w, src_h), _PILImage.LANCZOS)
        bar.paste(body, (_TITLE_CAP_PX, 0), body)
    if not right_side:
        bar = bar.transpose(_PILImage.FLIP_LEFT_RIGHT)

    # 文字贴入组合层(右侧位置文字靠右,左侧靠左)
    local_text_x = (title_w - _H_PAD - text_w) if right_side else _H_PAD
    local_text_y = (_BODY_H - text_h) // 2
    bar.paste(text_img, (int(local_text_x), int(local_text_y)), text_img)

    # 超出「该位置预留的标题区宽度」则整体等比缩小:位置定义里的 title 框已避开角上徽章,
    # 按它的宽度收口,窄比例(如 3:4)下标题不会顶到/压住徽章(帽+文字一起缩,保比例)。
    tb = position["title"]
    avail_w = max(40, int((tb[2] - tb[0]) * img_w))
    if title_w > avail_w:
        s = avail_w / title_w
        bar = bar.resize((max(1, int(title_w * s)), max(1, int(src_h * s))), _PILImage.LANCZOS)

    bw, _bh = bar.size
    ty = int(tb[1] * img_h)   # bar 顶边对齐 title 框顶边
    # 水平摆放:固定像素内缩(各比例一致),距离由该角自己的 title_edge 决定 —— 与缩放(avail_w)无关。
    # 想让某个角更贴边/更进,只调 _POSITION_DEFS 里那个角的 title_edge,互不影响、也不动缩放。
    edge = int(position.get("title_edge", 0))
    tx = (img_w - bw - edge) if right_side else edge
    cover.paste(bar, (int(tx), ty), bar)


def _nine_slice(src: _PILImage.Image, target_w: int, target_h: int) -> _PILImage.Image:
    """九宫格拉伸:四角保持原始像素,四边单轴拉伸,中心透明。"""
    src_w, src_h = src.size
    cw, ch = _FRAME_CORNER_W, _FRAME_CORNER_H
    result = _PILImage.new("RGBA", (target_w, target_h), (0, 0, 0, 0))

    def _paste(box: tuple[int, int, int, int], dx: int, dy: int, dw: int, dh: int) -> None:
        if dw <= 0 or dh <= 0:
            return
        region = src.crop(box)
        if region.size != (dw, dh):
            region = region.resize((dw, dh), _PILImage.LANCZOS)
        result.paste(region, (dx, dy), region)

    mid_w, mid_h = target_w - 2 * cw, target_h - 2 * ch
    _paste((0, 0, cw, ch), 0, 0, cw, ch)
    _paste((src_w - cw, 0, src_w, ch), target_w - cw, 0, cw, ch)
    _paste((0, src_h - ch, cw, src_h), 0, target_h - ch, cw, ch)
    _paste((src_w - cw, src_h - ch, src_w, src_h), target_w - cw, target_h - ch, cw, ch)
    _paste((cw, 0, src_w - cw, ch), cw, 0, mid_w, ch)
    _paste((cw, src_h - ch, src_w - cw, src_h), cw, target_h - ch, mid_w, ch)
    _paste((0, ch, cw, src_h - ch), 0, ch, cw, mid_h)
    _paste((src_w - cw, ch, src_w, src_h - ch), target_w - cw, ch, cw, mid_h)
    return result


class CoverEngine(LLMBaseEngine):
    """封面引擎:视觉识别(文字/主体/配色)+ PIL 合成,一次产出 4 个比例封面。

    用法::

        with CoverEngine() as eng:
            result = eng.infer(input_data="cover.jpg", output="cover_final.jpg")
            # result["outputs"]  → {"16:9":Path, "4:3":Path, "1:1":Path, "3:4":Path}
            # result["output"]   → Path(16:9 主输出)
            # result["title"]    → str(中文标题)
    """

    _MODEL_NAME = "gemma4:latest"        # 视觉任务(文字框/主体框/配色)
    _TEXT_MODEL_NAME = "qwen3.6:27b"     # 所有非视觉任务(标题翻译等)统一用此模型
    _THINK = False
    _TITLE_MAX_ATTEMPTS = 3              # 标题超长时带反馈重写的最大尝试次数(1 次生成 + 2 次压缩)

    def _infer_impl(  # type: ignore[override]
        self,
        input_data: str | Path,
        output: str | Path | None = None,
        video_title: str = "",
        video_description: str = "",
        glossary: "dict[str, str] | None" = None,
    ) -> dict[str, Any]:
        """识别一次(文字/主体/配色/标题)→ 对 4 个比例各自智能裁剪 + 选位 + 叠层。

        失败回退:把原图复制为各比例输出(不带叠层),绝不中断管线。
        """
        import shutil

        img_path = Path(input_data)
        if not img_path.exists():
            raise FileNotFoundError(f"封面图不存在: {img_path}")
        primary = Path(output) if output else img_path.with_stem(img_path.stem + "_cover")

        try:
            return self._process_cover(img_path, primary, video_title, video_description, glossary)
        except Exception as exc:
            logger.warning("CoverEngine: 处理失败,回退原图 path=%s err=%s",
                           img_path.name, exc, layer="MODEL", component="CoverEngine")
            outputs: dict[str, Any] = {}
            for key, _ratio, suffix in _RATIOS:
                out = primary if suffix == "" else primary.with_stem(primary.stem + suffix)
                if img_path.resolve() != out.resolve():
                    shutil.copy2(img_path, out)
                outputs[key] = out
            return {"outputs": outputs, "output": outputs["16:9"],
                    "color_id": None, "position": None, "title": ""}

    def _process_cover(
        self,
        img_path: Path,
        primary: Path,
        video_title: str,
        video_description: str,
        glossary: "dict[str, str] | None",
    ) -> dict[str, Any]:
        src = _PILImage.open(img_path).convert("RGB")
        img_w, img_h = src.size
        logger.info("CoverEngine: 分析封面 path=%s size=%dx%d", img_path.name, img_w, img_h,
                    layer="MODEL", component="CoverEngine")

        img_b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")

        # ── 阶段一:视觉识别(文字框 + 主体框 + 配色),均在源图上做一次 ──────────
        text_boxes, raw_text, subject = self._detect(img_b64)
        focus = (((subject[0] + subject[2]) / 2, (subject[1] + subject[3]) / 2)
                 if subject else (0.5, 0.5))
        logger.info("CoverEngine: 识别 文字框=%d 主体=%s raw=%s",
                    len(text_boxes), bool(subject), raw_text[:60],
                    layer="MODEL", component="CoverEngine")

        color_id = self._parse_id(self._call_vision(img_b64, self._build_color_prompt()), _COLORS)
        logger.info("CoverEngine: 配色 id=%d label=%s", color_id, _COLORS[color_id]["label"],
                    layer="MODEL", component="CoverEngine")

        # ── 阶段二:卸载视觉模型 → 跑标题翻译(非视觉,用 27b;按 16:9 宽度定字数,窄图渲染自适应缩小)──
        # 切到 27b 前先轮询确认视觉模型显存已释放,避免两模型同驻 OOM。
        self._unload_all_running()
        title = ""
        if raw_text.strip() or video_title.strip():
            max_chars = max(4, int((1280 * 2 / 3 - _TITLE_CAP_PX) / _TITLE_PX_PER_CHAR))
            title = self._translate_condensed(
                raw_text, max_chars, self._TEXT_MODEL_NAME,
                video_title=video_title, video_description=video_description, glossary=glossary,
            )
        logger.info("CoverEngine: 中文标题 title=%s", title, layer="MODEL", component="CoverEngine")
        # 标题模型(27b)用完轮询确认显存回收 —— _release_resources 只卸载默认视觉模型,
        # 不会卸 27b;不在此收回则它会滞留显存,拖累后续管线 GPU 步骤。
        self._unload_all_running()

        frame_path = _ASSETS_DIR / _COLORS[color_id]["frame"]
        title_path = _ASSETS_DIR / _COLORS[color_id]["title"]

        # ── 阶段三:逐比例智能裁剪 + 本画布选位 + 叠层 ────────────────────────────
        outputs: dict[str, Any] = {}
        for key, ratio, suffix in _RATIOS:
            canvas, tf, cw, ch = _fit_to_ratio(src, ratio, focus)
            positions = _resolve_positions(cw, ch)
            tb_canvas = [b for b in (_remap_box(t, tf) for t in text_boxes) if b]
            subj_canvas = _remap_box(subject, tf) if subject else None
            pos = positions[_choose_position(positions, tb_canvas, subj_canvas)]
            out = primary if suffix == "" else primary.with_stem(primary.stem + suffix)
            # badge_side=tl(徽章在左)→ 标题在右;tr → 标题在左
            self._render(canvas, pos, frame_path, title_path, title,
                         right_side=pos["badge_side"] == "tl", output=out)
            outputs[key] = out
            logger.info("CoverEngine: %s %dx%d 选位=%s → %s",
                        key, cw, ch, pos["label"], out.name,
                        layer="MODEL", component="CoverEngine")

        return {"outputs": outputs, "output": outputs["16:9"],
                "color_id": color_id, "title": title}

    @staticmethod
    def _render(
        canvas: _PILImage.Image,
        position: dict[str, Any],
        frame_path: Path,
        title_path: Path,
        title: str,
        right_side: bool,
        output: Path,
    ) -> Path:
        cover = canvas.convert("RGBA")
        img_w, img_h = cover.size
        if title:
            _render_title_bar(cover, title, position, img_w, img_h, right_side, title_path)
        frame = _nine_slice(_PILImage.open(frame_path).convert("RGBA"), img_w, img_h)
        cover = _PILImage.alpha_composite(cover, frame)
        bx = position["badge"]
        badge = _PILImage.open(_BADGE_PATH).convert("RGBA")   # 原始像素,不缩放
        cover.paste(badge, (int(bx[0] * img_w), int(bx[1] * img_h)), badge)
        output.parent.mkdir(parents=True, exist_ok=True)
        cover.convert("RGB").save(output, "JPEG", quality=95)
        return output

    # ── 视觉识别 ────────────────────────────────────────────────────────────
    def _call_vision(self, img_b64: str, prompt: str) -> str:
        resp = self.model.generate(
            model=self.model_name, prompt=prompt, images=[img_b64],
            options={"temperature": 0.0}, stream=False,
        )
        return str(getattr(resp, "response", "") or "").strip()

    def _detect(self, img_b64: str) -> tuple[list[list[float]], str, list[float] | None]:
        """一次视觉调用拿:全部文字框 + 原始文字 + 主体框(归一化 0–1,左上原点)。"""
        prompt = (
            "Look at this image.\n"
            "1) Find ALL visible text blocks (titles, logos, labels).\n"
            "2) Find the MAIN SUBJECT (face / person / focal object) bounding box.\n"
            "Coordinates are [x1,y1,x2,y2] normalized 0.0-1.0, origin top-left.\n"
            "Reply EXACTLY in this format:\n"
            "BOXES: [x1,y1,x2,y2] [x1,y1,x2,y2] ...\n"
            "SUBJECT: [x1,y1,x2,y2]\n"
            "TEXT: all text verbatim"
        )
        raw = self._call_vision(img_b64, prompt)
        box_re = re.compile(r"\[\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*\]")

        def _parse_boxes(s: str) -> list[list[float]]:
            out = []
            for m in box_re.finditer(s):
                b = [float(m.group(i)) for i in range(1, 5)]
                if all(0.0 <= v <= 1.0 for v in b) and b[2] > b[0] and b[3] > b[1]:
                    out.append(b)
            return out

        text_boxes: list[list[float]] = []
        subject: list[float] | None = None
        raw_text = ""
        for line in raw.splitlines():
            line = line.strip()
            if line.startswith("BOXES:"):
                text_boxes = _parse_boxes(line[len("BOXES:"):])
            elif line.startswith("SUBJECT:"):
                sb = _parse_boxes(line[len("SUBJECT:"):])
                subject = sb[0] if sb else None
            elif line.startswith("TEXT:"):
                raw_text = line[len("TEXT:"):].strip()
        return text_boxes, raw_text, subject

    def _translate_condensed(
        self,
        raw_text: str,
        max_chars: int,
        model_name: str | None = None,
        video_title: str = "",
        video_description: str = "",
        glossary: "dict[str, str] | None" = None,
    ) -> str:
        """把原始素材改写成**完整通顺**的中文标题,无标点,目标 max_chars 汉字内(空格不计)。

        超长时不硬截断(那会拦腰砍成残句),而是反馈给模型重写压缩;重试仍超长则返回
        最短的完整候选(渲染层会等比缩小适配窄图)。绝不输出残句。
        """
        min_chars = max(max_chars - 3, max_chars * 3 // 4)
        glossary_block = ""
        if glossary:
            pairs = "; ".join(f"{s} → {t}" for s, t in glossary.items())
            glossary_block = f" Use the following term glossary for consistent translation: {pairs}."
        system_msg = (
            "You are a professional Chinese localization editor for short video thumbnails. "
            "Your task: write a punchy Chinese thumbnail title that accurately reflects the video topic. "
            "Rules: no punctuation marks of any kind; spaces between words are allowed; "
            f"You MUST output between {min_chars} and {max_chars} Chinese characters (spaces do not count). "
            f"If the result is shorter than {min_chars} characters, "
            "add vivid descriptive words or expand the meaning to reach the minimum. "
            f"Hard limit: NEVER exceed {max_chars} characters."
            + glossary_block +
            " Reply with ONLY the Chinese title, nothing else."
        )
        user_parts: list[str] = []
        if video_title.strip():
            user_parts.append(f"Video title: {video_title.strip()}")
        if video_description.strip():
            user_parts.append(f"Video description: {video_description.strip()[:400]}")
        if raw_text.strip():
            user_parts.append(f"Thumbnail text (OCR): {raw_text.strip()}")
        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": "\n".join(user_parts) or raw_text},
        ]

        def _n(s: str) -> int:   # 汉字数(空格不计)
            return sum(1 for ch in s if ch != " ")

        # 超长不再硬截断(会拦腰砍断成残句),改为把超长结果反馈给模型重写成更短的完整句。
        # 全程留存"最短的完整候选"兜底:重试仍超长时返回它(完整 > 合规),渲染层会等比缩小适配。
        best = ""
        for attempt in range(self._TITLE_MAX_ATTEMPTS):
            resp = self._ollama_chat_with_retry(
                self.model, model=model_name or self.model_name, messages=messages,
                options={"temperature": 0.3 if attempt == 0 else 0.5,
                         "num_predict": max_chars * 4}, think=False,
            )
            cand = (resp.message.content or "").strip()
            if not cand:
                continue
            n = _n(cand)
            if not best or n < _n(best):   # 保留最短的完整候选
                best = cand
            if n <= max_chars:
                return cand
            # 反馈超长事实,要求重写为完整短句(不许截断),进入下一轮
            messages = messages + [
                {"role": "assistant", "content": cand},
                {"role": "user", "content": (
                    f"The title \"{cand}\" has {n} Chinese characters, exceeding the {max_chars}-char limit. "
                    f"Rewrite it as a COMPLETE, fluent title within {max_chars} characters — "
                    "do NOT truncate; use shorter words or rephrase. Reply with ONLY the title."
                )},
            ]
        return best

    @staticmethod
    def _build_color_prompt() -> str:
        return (
            "You are selecting a color scheme for a video thumbnail overlay.\n"
            "The three options are:\n"
            "  0: Gold (warm golden borders and accents)\n"
            "  1: Blue (cool blue borders and accents)\n"
            "  2: Red (bold red borders and accents)\n\n"
            "Look at the image. Choose the color that provides the best visual contrast "
            "and aesthetic harmony with the image's dominant colors and mood.\n"
            "Reply with ONLY a single integer — 0, 1, or 2. No explanation."
        )

    @staticmethod
    def _parse_id(raw: str, options: list[dict[str, Any]]) -> int:
        valid_ids = {int(o["id"]) for o in options}
        for m in re.finditer(r"\b(\d+)\b", raw):
            if (c := int(m.group(1))) in valid_ids:
                return c
        logger.warning("CoverEngine: 无法解析合法 id,回退首项 raw=%s", raw[:120],
                       layer="MODEL", component="CoverEngine")
        return int(options[0]["id"])
