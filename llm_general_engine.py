from .llm_base_engine import LLMBaseEngine
from typing import Optional, Iterator


class LLMGeneralEngine(LLMBaseEngine):
    """通用 LLM 任务引擎。

    用户只需：传入 prompt → 获取回复
    支持系统提示词、对话历史、流式输出
    """

    # _MODEL_NAME = "gemma4:latest"
    # _MODEL_NAME = "qwen3.6:27b"
    _MODEL_NAME = "gemma2:27b"

    _INFERENCE_PARAMS = {
        "temperature": 0.2,   # 低温度：纠错/规划/元数据等需稳定、少发挥
        "top_p": 0.9,
        "num_ctx": 8192,      # 更大上下文，适合长文本任务
    }

    def _infer_impl( # type: ignore
        self,
        prompt: str,
        system: Optional[str] = None,
        history: Optional[list[dict]] = None,
        stream: bool = False,
    ) -> str | Iterator[str]:
        """执行通用 LLM 推理。

        Args:
            prompt: 用户输入
            system: 系统提示词（可选）
            history: 对话历史（可选）格式：[{"role": "user/assistant", "content": "..."}]
            stream: 是否流式输出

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

        return super()._infer_impl(local_messages, stream=stream)
