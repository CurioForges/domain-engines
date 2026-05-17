"""PaddleOCR 文字检测引擎。

职责：检测图片中的文字区域，返回 bounding box、识别文本与置信度。
主要用于封面图文字区域定位，供后续 inpaint + 文字替换流程使用。
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

from .base import BaseModel
from src.common import logger


class PaddleOCREngine(BaseModel):
    """PaddleOCR 文字检测 + 识别引擎。

    用法：
        with PaddleOCREngine() as engine:
            result = engine.infer(Path("cover.jpg"))
            for r in result["regions"]:
                print(r["text"], r["bbox"], r["confidence"])

    返回的 bbox 为轴对齐矩形 {"x1", "y1", "x2", "y2"}（像素坐标）。
    points 为原始四边形四个角点，适合旋转文字场景。
    regions 按面积从大到小排序，方便直接取 [0] 拿最大文字块。
    """

    _MODEL_NAME = "paddleocr-v3"
    # PaddleOCR 是 CPU 推理为主，不占 GPU，device 标记为 cpu
    _LOAD_PROGRESS_REFRESH_SEC: float = 0.0
    _INFER_PROGRESS_REFRESH_SEC: float = 0.0

    def __init__(
        self,
        lang: str = "en",
        use_gpu: bool = False,
    ) -> None:
        """
        Args:
            lang:    识别语言，封面英文标题用 "en"，中英混排用 "ch"。
            use_gpu: 是否使用 GPU 加速（通常 CPU 已足够快）。
        """
        super().__init__()
        self.model_name = self._MODEL_NAME
        self._lang = lang
        self._use_gpu = use_gpu
        self.device = "cpu" if not use_gpu else "auto"

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        from paddleocr import PaddleOCR  # type: ignore[import]

        self.model = PaddleOCR(
            use_angle_cls=True,   # 支持旋转文字检测
            lang=self._lang,
            use_gpu=self._use_gpu,
        )
        self._model_source = f"paddleocr/{self._lang}"
        self._model_cache_path = str(Path.home() / ".paddleocr")
        logger.info(
            "PaddleOCR 加载完成 lang=%s use_gpu=%s",
            self._lang,
            self._use_gpu,
            layer="ENGINE",
            component="PaddleOCREngine",
        )

    def _infer_impl(  # type: ignore[override]
        self,
        image: Union[str, Path],
    ) -> dict:
        """检测图片中所有文字区域。

        Args:
            image: 图片路径。

        Returns:
            {
                "regions": [
                    {
                        "text":       识别出的文字字符串,
                        "confidence": 置信度 0-1,
                        "bbox":       {"x1", "y1", "x2", "y2"} 轴对齐矩形,
                        "points":     [[x,y]×4] 原始四边形角点,
                        "area":       像素面积（用于排序）,
                    },
                    ...  # 按面积从大到小排序
                ]
            }
        """
        src = Path(image)
        if not src.exists():
            raise FileNotFoundError(f"图片不存在: {src}")

        raw = self.model.ocr(str(src), cls=True)

        regions: list[dict] = []
        # PaddleOCR 返回 list[list[list]]，最外层是页（单图只有一页）
        for page in (raw or []):
            for item in (page or []):
                points, (text, confidence) = item
                # 轴对齐外接矩形
                xs = [p[0] for p in points]
                ys = [p[1] for p in points]
                x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
                area = (x2 - x1) * (y2 - y1)
                regions.append({
                    "text":       str(text),
                    "confidence": float(confidence),
                    "bbox":       {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                    "points":     [[float(x), float(y)] for x, y in points],
                    "area":       float(area),
                })

        regions.sort(key=lambda r: r["area"], reverse=True)

        logger.info(
            "PaddleOCR 检测完成 regions=%d image=%s",
            len(regions),
            src.name,
            layer="ENGINE",
            component="PaddleOCREngine",
        )
        return {"regions": regions}

    def _release_resources(self) -> None:
        if self.model is not None:
            del self.model
