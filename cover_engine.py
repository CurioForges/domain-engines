"""CoverEngine：选出最优封面布局并将素材合成到封面图片上。"""

from __future__ import annotations

import base64
import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image as _PILImage, ImageDraw as _PILDraw, ImageFont as _PILFont
from PIL import ImageFilter as _PILFilter

from .llm_base_engine import LLMBaseEngine
from src.common import logger


def compose_vertical(src_path: Any, out_path: Any, target_w: int, target_h: int) -> Path:
    """留白合成：把（已含标题的）16:9 封面居中放到竖版画布，背景用同图模糊压暗填充。

    用于抖音/快手(9:16)、小红书(3:4) 等竖版平台——横版内容不丢画面、不裁掉重点。
    """
    img = _PILImage.open(str(src_path)).convert("RGB")
    sw, sh = img.size
    # 背景：cover-fill 到目标尺寸 → 高斯模糊 → 压暗
    s = max(target_w / sw, target_h / sh)
    bw, bh = max(1, int(sw * s)), max(1, int(sh * s))
    bg = img.resize((bw, bh), _PILImage.LANCZOS)
    left, top = (bw - target_w) // 2, (bh - target_h) // 2
    bg = bg.crop((left, top, left + target_w, top + target_h))
    bg = bg.filter(_PILFilter.GaussianBlur(40))
    bg = _PILImage.eval(bg, lambda p: int(p * 0.55))
    # 前景：等比缩放后居中（优先适配宽度，过高则改适配高度）
    s2 = target_w / sw
    fw, fh = target_w, max(1, int(sh * s2))
    if fh > target_h:
        s2 = target_h / sh
        fw, fh = max(1, int(sw * s2)), target_h
    fg = img.resize((fw, fh), _PILImage.LANCZOS)
    bg.paste(fg, ((target_w - fw) // 2, (target_h - fh) // 2))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    bg.save(str(out_path), "JPEG", quality=90)
    return Path(out_path)


# ── 位置原始定义（徽章只定义 x 区间和 y 起点，高度由图片比例动态计算）────────────
# 坐标系：左上角为原点，归一化到 0.0–1.0。
# 左侧位置：徽章在右上角；右侧位置：徽章在左上角。
# 徽章宽度固定为图片宽度的 12%，高度 = 宽度 × (W/H)，使其在任意比例下视觉正方形。

_BADGE_MARGIN = 0.04   # 徽章与图片边缘的间距，以图片高度为基准

_RATIO_16_9 = 16 / 9   # ≈1.778
_RATIO_4_3  = 4 / 3    # ≈1.333
_RATIO_TOLERANCE = 0.05  # 比例判断容差

_POSITION_DEFS: list[dict[str, Any]] = [
    {"id": 0, "label": "左上", "title": [0.02, 0.08, 0.54, 0.28], "badge_side": "tr", "badge_vert": "top"},
    {"id": 1, "label": "左中", "title": [0.02, 0.30, 0.54, 0.52], "badge_side": "tr", "badge_vert": "mid"},
    {"id": 2, "label": "左下", "title": [0.02, 0.55, 0.62, 0.74], "badge_side": "tr", "badge_vert": "bot"},
    {"id": 3, "label": "右上", "title": [0.46, 0.08, 0.98, 0.28], "badge_side": "tl", "badge_vert": "top"},
    {"id": 4, "label": "右中", "title": [0.46, 0.30, 0.98, 0.52], "badge_side": "tl", "badge_vert": "mid"},
    {"id": 5, "label": "右下", "title": [0.38, 0.55, 0.98, 0.74], "badge_side": "tl", "badge_vert": "bot"},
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


def _resolve_positions(aspect_ratio: float, img_w: int, img_h: int) -> list[dict[str, Any]]:
    # margin 以图片高度为基准，宽高方向像素相等（高度在不同比例下不变）
    margin_px = _BADGE_MARGIN * img_h
    bw = _BADGE_W_PX / img_w  # 归一化宽（原始像素，不缩放）
    bh = _BADGE_H_PX / img_h  # 归一化高（原始像素，不缩放）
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
            "id": p["id"],
            "label": p["label"],
            "title": p["title"],
            "badge": [x1, y1, x2, round(y1 + bh, 4)],
        })
    return positions


def _build_templates(aspect_ratio: float) -> list[dict[str, Any]]:
    # 以固定高度 720 为基准推算宽度，与运行时保持一致（高度不变，宽度随比例变化）
    ref_h = 720
    ref_w = int(ref_h * aspect_ratio)
    positions = _resolve_positions(aspect_ratio, ref_w, ref_h)
    templates = []
    for c in _COLORS:
        for p in positions:
            templates.append({
                "id": c["id"] * len(_POSITION_DEFS) + p["id"],
                "label": f"{c['label']}·{p['label']}",
                "color_id": c["id"],
                "position_id": p["id"],
                "boxes": [p["title"], p["badge"], *_CORNERS],
            })
    return templates


DEFAULT_TEMPLATES: list[dict[str, Any]] = _build_templates(16 / 9)


def _render_title_bar(
    cover: _PILImage.Image,
    title_text: str,
    position: dict[str, Any],
    img_w: int,
    img_h: int,
    right_side: bool,
    title_path: Path = _ASSETS_DIR / "title-gold.png",
) -> None:
    """将文字框素材横向拉伸后合成到封面，直边紧贴封面边缘。"""
    _SIDE_OFFSET = 25  # 标题框整体向内缩进，为左右两侧垂直装饰留出空间
    _H_PAD   = 18  # 横向：文字与封面垂直边的内边距（像素）
    _BODY_H  = 65  # bar 主体高度（总高 77px 减去底部凸起 12px）
    _SOLID_H = 50  # 文字渲染区高度（在 _BODY_H 内）

    # ── 加载字体 ────────────────────────────────────────────────────────────────
    try:
        font = _PILFont.truetype(str(_TITLE_FONT_PATH), size=_TITLE_FONT_SIZE)
        try:
            font.set_variation_by_name("Bold")
        except Exception:
            pass
    except Exception:
        font = _PILFont.load_default()

    # ── 打开标题框素材，确定可用文字高度 ────────────────────────────────────────
    src = _PILImage.open(title_path).convert("RGBA")
    src_w, src_h = src.size
    max_text_h = _SOLID_H  # 文字渲染区高度

    # ── 将文字渲染为 RGBA 图片，按比例缩小（不放大）────────────────────────────
    text_img: _PILImage.Image | None = None
    text_w = text_h = 0
    if title_text:
        _probe = _PILDraw.Draw(_PILImage.new("RGBA", (1, 1)))
        bbox = _probe.textbbox((0, 0), title_text, font=font)
        raw_w = bbox[2] - bbox[0]
        raw_h = bbox[3] - bbox[1]

        # 渲染到精确尺寸的透明图（offset 修正 descent）
        text_img = _PILImage.new("RGBA", (raw_w, raw_h), (0, 0, 0, 0))
        _PILDraw.Draw(text_img).text((-bbox[0], -bbox[1]), title_text,
                                     fill=(255, 255, 255, 255), font=font)

        # 只缩小，不放大：若文字高超出可用高度则等比缩放
        if raw_h > max_text_h:
            scale = max_text_h / raw_h
            text_img = text_img.resize(
                (max(1, int(raw_w * scale)), max_text_h),
                _PILImage.LANCZOS,  # pyright: ignore[reportAttributeAccessIssue]
            )
        text_w, text_h = text_img.size

    # ── 标题框宽度：文字排版用 1/3 帽宽计算，帽素材渲染仍用完整 220px ─────────────
    _cap_layout = _TITLE_CAP_PX // 3   # 仅用于宽度/位置计算，让 bar 更紧凑
    title_w = _cap_layout + text_w + _H_PAD * 2

    # ── 横向拉伸标题框素材（帽仍以原始 220px 渲染，允许与 body 叠压）────────────
    bar = _PILImage.new("RGBA", (title_w, src_h), (0, 0, 0, 0))
    cap = src.crop((0, 0, _TITLE_CAP_PX, src_h))
    bar.paste(cap, (0, 0), cap)   # 220px 帽贴入 bar，超出 bar 右边界的部分被裁掉
    body_dst_w = title_w - _TITLE_CAP_PX
    if body_dst_w > 0:
        body_src = src.crop((_TITLE_CAP_PX, 0, src_w, src_h))
        body = body_src.resize((body_dst_w, src_h), _PILImage.LANCZOS)  # pyright: ignore[reportAttributeAccessIssue]
        bar.paste(body, (_TITLE_CAP_PX, 0), body)

    if not right_side:
        bar = bar.transpose(_PILImage.FLIP_LEFT_RIGHT)  # pyright: ignore[reportAttributeAccessIssue]

    # ── 粘贴标题框，垂直居中于 title 包围盒 ────────────────────────────────────
    tb = position["title"]
    ty1 = int(tb[1] * img_h)
    ty = ty1  # bar 顶边对齐包围盒顶边
    tx = img_w - title_w - _SIDE_OFFSET if right_side else _SIDE_OFFSET
    cover.paste(bar, (tx, ty), bar)

    # ── 将文字图贴入封面，对齐到封面垂直边 ─────────────────────────────────────
    if text_img is not None:
        # 在 bar 主体高（65px，不含底部凸起）内等距居中
        text_y = ty + (_BODY_H - text_h) // 2
        text_x = (img_w - _H_PAD - text_w - _SIDE_OFFSET) if right_side else (_H_PAD + _SIDE_OFFSET)
        cover.paste(text_img, (text_x, text_y), text_img)


def _nine_slice(src: _PILImage.Image, target_w: int, target_h: int) -> _PILImage.Image:
    """九宫格拉伸：四角保持原始像素，四边单轴拉伸，中心保持透明。"""
    src_w, src_h = src.size
    cw, ch = _FRAME_CORNER_W, _FRAME_CORNER_H
    result = _PILImage.new("RGBA", (target_w, target_h), (0, 0, 0, 0))

    def _paste(box: tuple[int, int, int, int], dx: int, dy: int, dw: int, dh: int) -> None:
        if dw <= 0 or dh <= 0:
            return
        region = src.crop(box)
        if region.size != (dw, dh):
            region = region.resize((dw, dh), _PILImage.LANCZOS)  # pyright: ignore[reportAttributeAccessIssue]
        result.paste(region, (dx, dy), region)

    mid_w = target_w - 2 * cw
    mid_h = target_h - 2 * ch

    # 四角（不缩放）
    _paste((0,          0,          cw,       ch      ), 0,              0,              cw,    ch)
    _paste((src_w - cw, 0,          src_w,    ch      ), target_w - cw,  0,              cw,    ch)
    _paste((0,          src_h - ch, cw,       src_h   ), 0,              target_h - ch,  cw,    ch)
    _paste((src_w - cw, src_h - ch, src_w,    src_h   ), target_w - cw,  target_h - ch,  cw,    ch)

    # 四边（单轴拉伸）
    _paste((cw,       0,          src_w - cw, ch      ), cw, 0,             mid_w, ch)    # 顶
    _paste((cw,       src_h - ch, src_w - cw, src_h   ), cw, target_h - ch, mid_w, ch)    # 底
    _paste((0,        ch,         cw,         src_h-ch), 0,  ch,            cw,    mid_h)  # 左
    _paste((src_w-cw, ch,         src_w,      src_h-ch), target_w-cw, ch,   cw,    mid_h)  # 右

    return result


class CoverEngine(LLMBaseEngine):
    """封面引擎：LLM 选出最优配色与位置，PIL 将素材合成到封面图上。

    LLM 调用（各一次）：
    - 位置选择（0–5）：选遮挡重要内容最少的区域。
    - 颜色选择（0–2）：选与图片色调对比最佳的配色。

    合成步骤：
    1. 将帧叠加图（frame）alpha 合成到封面上（全尺寸 RGBA PNG）。
    2. 将徽章图（badge）缩放到比例正确的区域后粘贴。

    用法示例::

        with CoverEngine() as eng:
            result = eng.infer(input_data="cover.jpg", output="cover_final.jpg")
            # result["output"]      → Path（合成结果）
            # result["template_id"] → int
            # result["position"]    → dict（位置信息，含 title/badge 归一化坐标）
    """

    _MODEL_NAME = "gemma4:latest"
    _TITLE_MODEL_NAME = "qwen3.6:27b"
    _THINK = False

    def _infer_impl(  # type: ignore[override]
        self,
        input_data: str | Path,
        output: str | Path | None = None,
        video_title: str = "",
        video_description: str = "",
        glossary: "dict[str, str] | None" = None,
    ) -> dict[str, Any]:
        """OCR 检测封面文字 → 翻译为中文标题 → LLM 选位置与配色 → 合成封面。

        输入比例决定输出数量：
        - 16:9 横版：输出 16:9 和 4:3 两张封面图
        - 竖版（ratio < 1.0）：仅在左下角贴徽章，不做其他处理
        - 其他比例：输出一张封面图

        Args:
            input_data: 封面底图路径（jpg / png / webp）。
            output:     主输出路径；为 None 时在底图同目录生成 *_cover.jpg。
                        16:9 时 4:3 副输出自动在主输出路径上追加 _4_3 后缀。

        Returns:
            dict 包含：
            - ``outputs``     所有输出图片 Path 列表
            - ``output``      主输出图片 Path（outputs[0]）
            - ``template_id`` 选中的模板 ID（int，竖版为 None）
            - ``color_id``    配色 ID（0 金 / 1 蓝 / 2 红，竖版为 None）
            - ``position``    位置 dict（含 label、title、badge 归一化坐标，竖版为 None）
            - ``title``       填入文字框的中文标题（str，竖版为空字符串）
        """
        import shutil

        img_path = Path(input_data)
        if not img_path.exists():
            raise FileNotFoundError(f"封面图不存在: {img_path}")

        _fallback_out = Path(output) if output else img_path.with_stem(img_path.stem + "_cover")

        try:
            return self._process_cover(img_path, output, video_title, video_description, glossary)
        except Exception as exc:
            logger.warning(
                "CoverEngine: 处理失败，回退原图 path=%s err=%s",
                img_path.name, exc,
                layer="MODEL", component="CoverEngine",
            )
            if img_path.resolve() != _fallback_out.resolve():
                shutil.copy2(img_path, _fallback_out)
            return {
                "outputs": [_fallback_out],
                "output": _fallback_out,
                "template_id": None,
                "color_id": None,
                "position": None,
                "title": "",
            }

    def _process_cover(
        self,
        img_path: Path,
        output: str | Path | None,
        video_title: str = "",
        video_description: str = "",
        glossary: "dict[str, str] | None" = None,
    ) -> dict[str, Any]:
        with _PILImage.open(img_path) as _img:
            img_w, img_h = _img.size
        aspect_ratio = img_w / img_h

        logger.info(
            "CoverEngine: 分析封面 path=%s size=%dx%d ratio=%.3f",
            img_path.name, img_w, img_h, aspect_ratio,
            layer="MODEL", component="CoverEngine",
        )

        # ── 竖版：仅贴徽章 ────────────────────────────────────────────────────
        if aspect_ratio < 1.0 - _RATIO_TOLERANCE:
            out_path = self._render_badge_only(img_path, _BADGE_PATH, output)
            logger.info("CoverEngine: 竖版封面，仅添加徽标 output=%s", out_path.name,
                        layer="MODEL", component="CoverEngine")
            return {
                "outputs": [out_path],
                "output": out_path,
                "template_id": None,
                "color_id": None,
                "position": None,
                "title": "",
            }

        # ── pillarbox：宽版图片中包含竖版内容（如黑/灰边框的竖版视频截图）────────
        # 仅对明显宽于 4:3 的图片检测，4:3 及更窄比例直接走模板渲染
        content_x1 = (
            self._detect_pillarbox(img_path, img_w, img_h)
            if aspect_ratio > _RATIO_4_3 + _RATIO_TOLERANCE
            else None
        )
        if content_x1 is not None:
            margin_px = int(_BADGE_MARGIN * img_h)
            cover = _PILImage.open(img_path).convert("RGBA")
            badge = _PILImage.open(_BADGE_PATH).convert("RGBA")
            bx = content_x1 + margin_px
            by = img_h - badge.height - margin_px
            cover.paste(badge, (bx, by), badge)
            out_path = Path(output) if output else img_path.with_stem(img_path.stem + "_cover")
            cover.convert("RGB").save(out_path, quality=95)
            logger.info(
                "CoverEngine: pillarbox 检测，内容区 x1=%d 徽章位置=(%d,%d) output=%s",
                content_x1, bx, by, out_path.name,
                layer="MODEL", component="CoverEngine",
            )
            return {
                "outputs": [out_path],
                "output": out_path,
                "template_id": None,
                "color_id": None,
                "position": None,
                "title": "",
            }

        is_16_9 = abs(aspect_ratio - _RATIO_16_9) < _RATIO_TOLERANCE
        positions = _resolve_positions(aspect_ratio, img_w, img_h)

        img_b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
        max_title_chars = int((img_w * 2 / 3 - _TITLE_CAP_PX) / _TITLE_PX_PER_CHAR)

        # ── 阶段一：Vision 模型批量调用（文字检测 → 选位置 → 选配色）────────
        text_boxes, raw_text = self._detect_text(img_b64)
        logger.info("CoverEngine: 文字检测 boxes=%d raw=%s",
                    len(text_boxes), raw_text[:80],
                    layer="MODEL", component="CoverEngine")

        pos_raw = self._call_vision(img_b64, self._build_position_prompt(positions, text_boxes))
        logger.info("CoverEngine: 位置响应 raw=%s", pos_raw[:120],
                    layer="MODEL", component="CoverEngine")
        position_id = self._parse_id(pos_raw, positions)
        selected_position = positions[position_id]
        logger.info("CoverEngine: 选中位置 id=%d label=%s",
                    position_id, selected_position["label"],
                    layer="MODEL", component="CoverEngine")

        color_raw = self._call_vision(img_b64, self._build_color_prompt())
        logger.info("CoverEngine: 配色响应 raw=%s", color_raw[:120],
                    layer="MODEL", component="CoverEngine")
        color_id = self._parse_id(color_raw, _COLORS)
        logger.info("CoverEngine: 选中配色 id=%d label=%s",
                    color_id, _COLORS[color_id]["label"],
                    layer="MODEL", component="CoverEngine")

        # ── 阶段二：卸载所有 Ollama 模型，为 27b 标题模型腾出显存 ────────────
        self._unload_all_running()

        title = ""
        if raw_text.strip() or video_title.strip():
            title = self._translate_condensed(
                raw_text, max_title_chars, self._TITLE_MODEL_NAME,
                video_title=video_title, video_description=video_description,
                glossary=glossary,
            )
        logger.info("CoverEngine: 中文标题 chars=%d/%d title=%s",
                    len(title), max_title_chars, title,
                    layer="MODEL", component="CoverEngine")

        try:
            self.model.generate(model=self._TITLE_MODEL_NAME, prompt="", keep_alive=0)
            logger.info("CoverEngine: 已卸载 title 模型 model=%s", self._TITLE_MODEL_NAME,
                        layer="MODEL", component="CoverEngine")
        except Exception as _e:
            logger.warning("CoverEngine: 卸载 title 模型异常 err=%s", _e,
                           layer="MODEL", component="CoverEngine")

        template_id = color_id * len(_POSITION_DEFS) + position_id
        label = f"{_COLORS[color_id]['label']}·{selected_position['label']}"
        logger.info("CoverEngine: 最终模板 id=%d label=%s", template_id, label,
                    layer="MODEL", component="CoverEngine")

        frame_path = _ASSETS_DIR / _COLORS[color_id]["frame"]
        title_path = _ASSETS_DIR / _COLORS[color_id]["title"]
        right_side = position_id >= 3

        # ── 主输出（原始比例）────────────────────────────────────────────────
        primary_out = Path(output) if output else img_path.with_stem(img_path.stem + "_cover")
        out_primary = self._render(
            img_path, _BADGE_PATH, frame_path, title_path,
            selected_position, img_w, img_h, title, right_side, primary_out,
        )
        logger.info("CoverEngine: 合成完成(主) output=%s", out_primary.name,
                    layer="MODEL", component="CoverEngine")

        outputs = [out_primary]

        # ── 16:9 额外输出 4:3 裁剪版 ─────────────────────────────────────────
        if is_16_9:
            crop_w = int(img_h * _RATIO_4_3)
            cx1 = (img_w - crop_w) // 2
            crop_box = (cx1, 0, cx1 + crop_w, img_h)
            positions_4_3 = _resolve_positions(_RATIO_4_3, crop_w, img_h)
            pos_4_3 = positions_4_3[min(position_id, len(positions_4_3) - 1)]
            sec_out = primary_out.with_stem(primary_out.stem + "_4_3")
            out_4_3 = self._render(
                img_path, _BADGE_PATH, frame_path, title_path,
                pos_4_3, crop_w, img_h, title, right_side, sec_out, crop=crop_box,
            )
            logger.info("CoverEngine: 合成完成(4:3) output=%s", out_4_3.name,
                        layer="MODEL", component="CoverEngine")
            outputs.append(out_4_3)

        return {
            "outputs": outputs,
            "output": outputs[0],
            "template_id": template_id,
            "color_id": color_id,
            "position": selected_position,
            "title": title,
        }

    @staticmethod
    def _render(
        img_path: Path,
        badge_path: Path,
        frame_path: Path,
        title_path: Path,
        position: dict[str, Any],
        img_w: int,
        img_h: int,
        title: str,
        right_side: bool,
        output: str | Path | None,
        crop: tuple[int, int, int, int] | None = None,
    ) -> Path:
        cover = _PILImage.open(img_path).convert("RGBA")
        if crop:
            cover = cover.crop(crop)

        # 文字框在帧叠加层之下
        if title:
            _render_title_bar(cover, title, position, img_w, img_h, right_side, title_path)

        frame_src = _PILImage.open(frame_path).convert("RGBA")
        frame = _nine_slice(frame_src, img_w, img_h)
        cover = _PILImage.alpha_composite(cover, frame)

        bx = position["badge"]
        bx1 = int(bx[0] * img_w)
        by1 = int(bx[1] * img_h)
        badge = _PILImage.open(badge_path).convert("RGBA")  # 原始像素，不缩放
        cover.paste(badge, (bx1, by1), badge)

        out_path = Path(output) if output else img_path.with_stem(img_path.stem + "_cover")
        cover.convert("RGB").save(out_path, quality=95)
        return out_path

    @staticmethod
    def _render_badge_only(img_path: Path, badge_path: Path, output: str | Path | None) -> Path:
        """竖版封面：仅在左下角贴徽章，不添加标题框和帧叠加层。"""
        cover = _PILImage.open(img_path).convert("RGBA")
        img_w, img_h = cover.size
        margin_px = int(_BADGE_MARGIN * img_h)
        badge = _PILImage.open(badge_path).convert("RGBA")
        bx = margin_px
        by = img_h - margin_px - badge.height
        cover.paste(badge, (bx, by), badge)
        out_path = Path(output) if output else img_path.with_stem(img_path.stem + "_cover")
        cover.convert("RGB").save(out_path, quality=95)
        return out_path

    @staticmethod
    def _detect_pillarbox(img_path: Path, img_w: int, img_h: int) -> int | None:
        """pillarbox 检测：返回内容区左边界 content_x1，无 pillarbox 时返回 None。

        扫描方式：逐列计算灰度标准差，从两侧向内找第一个 std > 1.5 的列（内容边界）。
        满足以下两个条件时判定为 pillarbox：
          1. 左侧存在纯色边栏（content_x1 > 0）
          2. 内容区宽度 < 图片高度（内容为竖版比例）
        """
        with _PILImage.open(img_path) as _img:
            gray = np.array(_img.convert("L"), dtype=np.float32)
        col_std = np.std(gray, axis=0)

        content_x1 = 0
        for x in range(img_w // 3):
            if col_std[x] > 1.5:
                content_x1 = x
                break

        content_x2 = img_w
        for x in range(img_w - 1, img_w - (img_w // 3), -1):
            if col_std[x] > 1.5:
                content_x2 = x + 1
                break

        content_w = content_x2 - content_x1
        if content_x1 > 0 and content_w < img_h:
            return content_x1
        return None

    def _call_vision(self, img_b64: str, prompt: str) -> str:
        resp = self.model.generate(
            model=self.model_name,
            prompt=prompt,
            images=[img_b64],
            options={"temperature": 0.0},
            stream=False,
        )
        return str(getattr(resp, "response", "") or "").strip()

    def _detect_text(self, img_b64: str) -> tuple[list[list[float]], str]:
        """视觉检测：返回图中所有文字的归一化坐标 + 原始文字内容（不翻译）。

        Returns:
            (text_boxes, raw_text)
            text_boxes: [[x1,y1,x2,y2], ...]  归一化 0.0–1.0
            raw_text:   图中检测到的原始文字（原语言）
        """
        prompt = (
            "Look at this image. Find ALL visible text blocks (titles, logos, labels, anything).\n"
            "For each block output its bounding box as [x1,y1,x2,y2] normalized 0.0-1.0 (origin top-left).\n"
            "Reply ONLY in this format:\n"
            "BOXES: [x1,y1,x2,y2] [x1,y1,x2,y2] ...\n"
            "TEXT: all text verbatim"
        )
        raw = self._call_vision(img_b64, prompt)
        text_boxes: list[list[float]] = []
        raw_text = ""
        for line in raw.splitlines():
            line = line.strip()
            if line.startswith("BOXES:"):
                content = line[len("BOXES:"):].strip()
                for m in re.finditer(
                    r"\[\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*\]",
                    content,
                ):
                    box = [float(m.group(i)) for i in range(1, 5)]
                    if all(0.0 <= v <= 1.0 for v in box):
                        text_boxes.append(box)
            elif line.startswith("TEXT:"):
                raw_text = line[len("TEXT:"):].strip()
        return text_boxes, raw_text

    def _translate_condensed(
        self,
        raw_text: str,
        max_chars: int,
        model_name: str | None = None,
        video_title: str = "",
        video_description: str = "",
        glossary: "dict[str, str] | None" = None,
    ) -> str:
        """将原始文字翻译为中文，无标点，不超过 max_chars 个汉字（空格不计入字数）。"""
        min_chars = max(max_chars - 3, max_chars * 3 // 4)
        glossary_block = ""
        if glossary:
            pairs = "; ".join(f"{s} → {t}" for s, t in glossary.items())
            glossary_block = (
                f" Use the following term glossary for consistent translation: {pairs}."
            )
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
            desc = video_description.strip()[:400]
            user_parts.append(f"Video description: {desc}")
        if raw_text.strip():
            user_parts.append(f"Thumbnail text (OCR): {raw_text.strip()}")
        user_msg = "\n".join(user_parts) or raw_text
        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]
        resp = self._ollama_chat_with_retry(
            self.model,
            model=model_name or self.model_name,
            messages=messages,
            options={"temperature": 0.3, "num_predict": max_chars * 4},
            think=False,
        )
        result = (resp.message.content or "").strip()
        # 安全截断：若模型仍超出字数限制
        non_space = [ch for ch in result if ch != " "]
        if len(non_space) > max_chars:
            kept: list[str] = []
            count = 0
            for ch in result:
                if ch == " ":
                    kept.append(ch)
                elif count < max_chars:
                    kept.append(ch)
                    count += 1
                else:
                    break
            result = "".join(kept).strip()
        return result

    @staticmethod
    def _build_position_prompt(
        positions: list[dict[str, Any]],
        text_boxes: list[list[float]] | None = None,
    ) -> str:
        lines = []
        for p in positions:
            t, b = p["title"], p["badge"]
            lines.append(
                f"  {p['id']} ({p['label']}): "
                f"title=[{t[0]:.2f},{t[1]:.2f}→{t[2]:.2f},{t[3]:.2f}]  "
                f"badge=[{b[0]:.2f},{b[1]:.2f}→{b[2]:.2f},{b[3]:.2f}]"
            )

        text_section = ""
        if text_boxes:
            boxes_str = "  ".join(
                f"[{b[0]:.2f},{b[1]:.2f}→{b[2]:.2f},{b[3]:.2f}]" for b in text_boxes
            )
            text_section = f"Existing text regions (OCR, must not be covered):\n  {boxes_str}\n\n"

        return (
            "You are selecting the best position for a video thumbnail overlay.\n"
            "Each option defines where title text and a small badge will be placed. "
            "Coordinates are normalized (0.0–1.0), origin at top-left. Format: [x1,y1→x2,y2].\n\n"
            "Positions:\n" + "\n".join(lines) + "\n\n"
            + text_section
            + "Evaluate each position using these two rules IN ORDER:\n"
            "  1. AVOID EXISTING TEXT (highest priority): the overlay boxes must not overlap "
            "the OCR text regions listed above.\n"
            "  2. AVOID SUBJECT (secondary): avoid covering the main visual subject "
            "(faces, characters, focal objects).\n"
            "Select the position whose boxes best satisfy both rules, prioritising rule 1.\n"
            "Reply with ONLY a single integer — the position ID (0–5). No explanation."
        )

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
            candidate = int(m.group(1))
            if candidate in valid_ids:
                return candidate
        logger.warning(
            "CoverEngine: 无法从响应解析合法 id，回退到首个选项 raw=%s",
            raw[:120],
            layer="MODEL", component="CoverEngine",
        )
        return int(options[0]["id"])
