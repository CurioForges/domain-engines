from .llm_base_engine import LLMBaseEngine
from typing import Optional


class LLMPartitionEngine(LLMBaseEngine):
    """Bilibili 分区分类专用 LLM 引擎。

    任务固定：从 type_list 候选集中选出最匹配的 tid，输出严格 JSON。
    分类任务无需复杂推理，使用较小模型 + 关闭 thinking 以降低延迟。
    """

    _MODEL_NAME = "qwen3.5:4b"
    _THINK = False

    _INFERENCE_PARAMS = {
        "temperature": 0.1,
        "top_p": 0.9,
        "num_ctx": 8192,
    }

    def _infer_impl(  # type: ignore
        self,
        prompt: str,
        system: Optional[str] = None,
    ) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        result = super()._infer_impl(messages, stream=False)
        assert isinstance(result, str)
        return result
