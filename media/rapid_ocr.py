"""浏览器截图 OCR：CPU 推理，每次调用独立子进程并释放模型。"""
from __future__ import annotations

from ..base import BaseModel


class RapidOCREngine(BaseModel):
    """浏览器截图 CPU OCR。接口 engines.RapidOCREngine。

    推理参数（data.kwargs）：
      image：图片文件路径（PNG/JPEG），或引擎数据引用，必填。
    返回 [识别条目,耗时]；每条为 [四角坐标,文字,置信度]。
    输入图片像素坐标原样返回；发布域按截图 DPR 换算 CSS 坐标。
    继承既有 CPU_ONLY 独立子进程机制，关闭调用即释放模型，不使用 GPU。
    """

    ENV = 'hf4-media'
    CPU_ONLY = True
    RAM_GB = 1.0

    def _load_impl(self, device_id=None):
        from rapidocr_onnxruntime import RapidOCR
        self.model = RapidOCR(det_use_cuda=False, cls_use_cuda=False, rec_use_cuda=False)

    def _infer_impl(self, image):
        return self.model(image)
