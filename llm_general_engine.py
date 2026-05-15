from .llm_base_engine import LLMBaseEngine
from typing import Optional, Iterator


class LLMGeneralEngine(LLMBaseEngine):
    """通用 LLM 任务引擎。

    用户只需：传入 prompt → 获取回复
    支持系统提示词、对话历史、流式输出
    """

    # _MODEL_NAME = "gemma4:31b"
    _MODEL_NAME = "qwen3.6:27b"
    # _MODEL_NAME = "qwen3.5:9b"
    # _MODEL_NAME = "gemma2:27b"
    _THINK = False

    _INFERENCE_PARAMS = {
        "temperature": 0.2,
        "top_p": 0.9,
        "num_ctx": 131072,
    }

    def _infer_impl( # type: ignore
        self,
        prompt: str,
        system: Optional[str] = None,
        history: Optional[list[dict]] = None,
        stream: bool = False,
        num_predict: Optional[int] = None,
    ) -> str | Iterator[str]:
        """执行通用 LLM 推理。

        Args:
            prompt: 用户输入
            system: 系统提示词（可选）
            history: 对话历史（可选）格式：[{"role": "user/assistant", "content": "..."}]
            stream: 是否流式输出
            num_predict: 最大输出 token 数（可选，含 thinking token）

        Returns:
            - stream=False：完整回复（str）
            - stream=True：文本块迭代器（Iterator[str]）
        """
        local_messages = []

        if system:
            local_messages.append({"role": "system", "content": system})

        if history:
            local_messages.extend(history)

        local_messages.append({"role": "user", "content": prompt})

        return super()._infer_impl(local_messages, stream=stream, num_predict=num_predict)
