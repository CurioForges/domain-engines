"""PaddleOCR 文字检测+识别引擎(PaddleOCR 3.x / PP-OCRv6 统一多语种)。
(自 src/engines/paddleocr_engine.py 移植,业务逻辑零改动,仅换 logger/base import、layer 归一 ENGINES。)

职责：检测图片中的文字区域，返回 bounding box、识别文本与置信度。
主要用于封面图文字提取与乱码校验。

PP-OCRv6 是统一多语种识别模型（简中/繁中/英文/日文/拼音等一个模型），**无需按 lang 分模型**，
中英混排一次读出。模型由 PaddleX 自动下载到 checkpoints/paddlex/official_models
（见 BaseModel._ensure_model_cache_env 设的 PADDLE_PDX_CACHE_HOME）。

独立 Paddle 环境默认启用 oneDNN；enable_mkldnn 可显式控制，失败不静默禁用加速。
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Union

from ..base import BaseModel, load_local_first, models_dir
logger = logging.getLogger(__name__)


class PaddleOCREngine(BaseModel):
    """PaddleOCR 3.x 文字检测 + 识别引擎(PP-OCRv6 统一多语种)。
    
    用法：
        with PaddleOCREngine() as engine:
            result = engine.infer(Path("cover.jpg"))
            for r in result["regions"]:
                print(r["text"], r["bbox"], r["confidence"])
    
    返回的 bbox 为轴对齐矩形 {"x1", "y1", "x2", "y2"}（像素坐标）。
    points 为原始四边形四个角点，适合旋转文字场景。
    regions 按面积从大到小排序，方便直接取 [0] 拿最大文字块。
    
    接口地址：engines.PaddleOCREngine
    
    输入（data 为 JSON 对象）：
      init：构造参数对象，可省略。
      kwargs：推理参数对象，按下方参数填写。
      args：位置参数数组，可省略；与 kwargs 对应同一套推理参数，不重复填写。
    
    构造参数（data.init）：
      use_gpu：bool；可省略，默认 False。
      enable_mkldnn：bool；可省略，默认 True，CPU oneDNN 加速。
    
    构造说明：
    Args:
        use_gpu: 是否用 GPU 推理（CPU 通常已足够快；oneDNN 仅 CPU 路径，GPU 不受 bug 影响）。
    
    推理参数（data.kwargs）：
      image：Union[str, Path]；必填。
    
    参数与结果说明：
    检测图片中所有文字区域。
    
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
    
    返回值：
      dict
      普通值直接返回；图像、数组和张量返回引擎域文件引用，可传给后续引擎还原。
    
    执行约定：
      本域内串行完成加载、推理和资源释放；失败返回 execution_failed。
      call_id 可选，用于业务调用去重与取消；不传时采用内核 message_id。
      job_id、attempt、step 为可选审计字段。模型依赖与权重在实际调用时检查。
    """

    ENV = 'paddle-ocr'
    HEAVY_INFERENCE = True   # 载权重上 GPU:仅管线上下文可用(base 闸 + 纪律测试对拍)

    _MODEL_NAME = "paddleocr-v6"
    # PaddleOCR 默认 CPU 推理，不占 GPU
    _LOAD_PROGRESS_REFRESH_SEC: float = 0.0
    _INFER_PROGRESS_REFRESH_SEC: float = 0.0

    def __init__(self, use_gpu: bool = False, enable_mkldnn: bool = True) -> None:
        """
        Args:
            use_gpu: 是否用 GPU 推理（CPU 通常已足够快；oneDNN 仅 CPU 路径，GPU 不受 bug 影响）。
        """
        super().__init__()
        self.model_name = self._MODEL_NAME
        self._use_gpu = use_gpu
        self._enable_mkldnn = enable_mkldnn
        self.device = "gpu" if use_gpu else "cpu"

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        import os

        # 跳过 PaddleX 的模型源连通性探测（国内环境直连探测慢）。**必须在 import paddleocr 之前设**:
        # paddlex/utils/flags.py 在 import 时把它读成模块常量,import 之后再设无效(实测曾是空操作)。
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        from paddleocr import PaddleOCR  # type: ignore[import]

        # 本地优先:paddlex 缓存齐则直载;缺/坏才兜底联网(PaddleOCR 构造内自行下载官方模型)
        self.model = load_local_first(
            lambda: PaddleOCR(
                device=self.device,
                enable_mkldnn=self._enable_mkldnn,
                use_doc_orientation_classify=False,  # 封面无需整图方向矫正
                use_doc_unwarping=False,             # 封面无需去扭曲
                use_textline_orientation=True,       # 仍支持旋转文字行
            ),
            desc="PaddleOCR PP-OCRv6")
        self._model_source = "paddleocr/PP-OCRv6"
        self._model_cache_path = os.environ.get("PADDLE_PDX_CACHE_HOME", str(models_dir() / "paddlex"))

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

        results = self.model.predict(str(src))

        regions: list[dict] = []
        # 3.x:predict 返回 list（单图一个结果），每个含 rec_texts / rec_scores / rec_polys（四边形）
        for res in (results or []):
            data = res if isinstance(res, dict) else getattr(res, "json", {}).get("res", {})
            texts = data.get("rec_texts", []) or []
            scores = data.get("rec_scores", []) or []
            polys = data.get("rec_polys", data.get("dt_polys", [])) or []
            for i, text in enumerate(texts):
                pts = polys[i] if i < len(polys) else []
                points = [[float(p[0]), float(p[1])] for p in pts]
                if points:
                    xs = [p[0] for p in points]
                    ys = [p[1] for p in points]
                    x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
                else:
                    x1 = y1 = x2 = y2 = 0.0
                area = (x2 - x1) * (y2 - y1)
                regions.append({
                    "text":       str(text),
                    "confidence": float(scores[i]) if i < len(scores) else 0.0,
                    "bbox":       {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                    "points":     points,
                    "area":       float(area),
                })

        regions.sort(key=lambda r: r["area"], reverse=True)
        return {"regions": regions}

