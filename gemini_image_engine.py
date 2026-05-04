"""Gemini 图像生成引擎（Google Gen AI SDK）

从环境变量 GEMINI_API_KEY 读取 Key，调用 Gemini 图像生成模型。
支持纯文本生成与图文混合输入（封面改写等场景）。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from .base import BaseModel
from src.common import logger


class GeminiImageEngine(BaseModel):
    """Gemini 云端图像生成引擎。

    用法：
        with GeminiImageEngine() as e:
            out = e.infer("生成一张...", output_path=Path("cover.png"))

    API Key 来源：环境变量 GEMINI_API_KEY（必填）。
    """

    _MODEL_NAME = "gemini-3.1-flash-image-preview"
    # 云端 API，无本地 GPU 加载，不刷新进度行
    _LOAD_PROGRESS_REFRESH_SEC: float = 0.0
    _INFER_PROGRESS_REFRESH_SEC: float = 0.0

    def __init__(self, model: Optional[str] = None) -> None:
        super().__init__()
        self.model_name = model or self._MODEL_NAME
        self.device = "gemini-api"

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        """验证 API Key 并创建 genai.Client，存入 self.model。"""
        from google import genai  # type: ignore[import]

        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "Gemini API Key 未配置。请设置环境变量 GEMINI_API_KEY。"
            )
        self.model = genai.Client(api_key=api_key)
        self._model_source = str(self.model_name)
        # 纯远程 API 调用，无本地权重目录可上报。
        self._model_cache_path = None
        logger.info(
            "Gemini 客户端就绪 model=%s",
            self.model_name,
            layer="ENGINE",
            component="GeminiImageEngine",
        )

    def _infer_impl(  # type: ignore[override]
        self,
        prompt: str,
        reference_image: Optional[Path] = None,
        output_path: Optional[Path] = None,
    ) -> Path:
        """调用 Gemini 生成图像并保存。

        Args:
            prompt: 文本提示词（支持中英文）。
            reference_image: 参考图路径（可选）；传入时为图文混合输入。
            output_path: 输出图片路径（含扩展名，如 cover.png）。

        Returns:
            已保存的图片绝对路径。
        """
        from google.genai import types as genai_types  # type: ignore[import]
        from PIL import Image  # type: ignore[import]
        import io
        import mimetypes

        output_path = Path(output_path) if output_path is not None else Path("gemini_output.png")
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Imagen 系列用 generate_images；Gemini 系列用流式 generate_content_stream
        if self.model_name.startswith("imagen"):
            if reference_image is not None:
                logger.warning(
                    "Imagen 模型不支持参考图输入，reference_image 已忽略",
                    layer="ENGINE",
                    component="GeminiImageEngine",
                )
            response = self.model.models.generate_images(  # type: ignore[union-attr]
                model=self.model_name,
                prompt=prompt,
                config=genai_types.GenerateImagesConfig(number_of_images=1),
            )
            img_bytes = response.generated_images[0].image.image_bytes  # type: ignore[index]
            img = Image.open(io.BytesIO(img_bytes))  # type: ignore[arg-type]
            img.save(output_path)
        else:
            parts: list = [genai_types.Part.from_text(text=prompt)]
            if reference_image is not None:
                ref_bytes = Path(reference_image).read_bytes()
                mime = mimetypes.guess_type(str(reference_image))[0] or "image/jpeg"
                parts.append(genai_types.Part.from_bytes(data=ref_bytes, mime_type=mime))
            contents = [genai_types.Content(role="user", parts=parts)]
            config = genai_types.GenerateContentConfig(
                thinking_config=genai_types.ThinkingConfig(thinking_level="MINIMAL"),  # type: ignore[arg-type]
                response_modalities=["IMAGE", "TEXT"],
            )
            img = None
            for chunk in self.model.models.generate_content_stream(  # type: ignore[union-attr]
                model=self.model_name,
                contents=contents,  # type: ignore[arg-type]
                config=config,
            ):
                if chunk.parts is None:
                    continue
                for part in chunk.parts:
                    if part.inline_data and part.inline_data.data:
                        img = Image.open(io.BytesIO(part.inline_data.data))  # type: ignore[arg-type]
                        img.save(output_path)
                        break
                if img is not None:
                    break
            if img is None:
                raise RuntimeError("Gemini 未返回图像数据，请检查提示词或模型名称。")

        logger.info(
            "图像已保存 path=%s size=%dx%d",
            output_path,
            img.width,
            img.height,
            layer="ENGINE",
            component="GeminiImageEngine",
        )
        return output_path.resolve()

    def _release_resources(self) -> None:
        self.model = None
