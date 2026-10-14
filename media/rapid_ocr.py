"""浏览器截图 OCR：CPU 推理，每次调用独立子进程并释放模型。"""
from __future__ import annotations

from ..base import BaseModel


class RapidOCREngine(BaseModel):
    CPU_ONLY = True
    RAM_GB = 1.0

    def _load_impl(self, device_id=None):
        from rapidocr_onnxruntime import RapidOCR
        self.model = RapidOCR(det_use_cuda=False, cls_use_cuda=False, rec_use_cuda=False)

    def _infer_impl(self, image):
        return self.model(image)

