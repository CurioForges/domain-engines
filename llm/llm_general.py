from .llm_base import LLMBaseEngine
from typing import Optional, Iterator


class LLMGeneralEngine(LLMBaseEngine):
    """通用 LLM 任务引擎。
    
    用户只需：传入 prompt → 获取回复
    支持系统提示词、对话历史、流式输出
    
    接口地址：engines.LLMGeneralEngine
    
    输入（data 为 JSON 对象）：
      init：构造参数对象，可省略。
      kwargs：推理参数对象，按下方参数填写。
      args：位置参数数组，可省略；与 kwargs 对应同一套推理参数，不重复填写。
    
    构造参数（data.init）：
      model：Optional[str]；可省略，默认 None。
      host：str；可省略，默认 ''。
    
    构造说明：
    初始化 Ollama 推理引擎。
    
    Args:
        model: 模型名称(None=使用类默认)
        host: Ollama 服务地址(调用方从 engines_settings 注入;空=库内兜底源)
    
    推理参数（data.kwargs）：
      prompt：str；必填。
      system：Optional[str]；可省略，默认 None。
      history：Optional[list[dict]]；可省略，默认 None。
      stream：bool；可省略，默认 False。
      num_predict：Optional[int]；可省略，默认 None。
      images：Optional[list[str]]；可省略，默认 None。
    
    参数与结果说明：
    执行通用 LLM 推理。
    
    Args:
        prompt: 用户输入
        system: 系统提示词（可选）
        history: 对话历史（可选）格式：[{"role": "user/assistant", "content": "..."}]
        stream: 是否流式输出
        num_predict: 最大输出 token 数（可选，含 thinking token）
        images: 图片列表（base64 字符串或本地路径），传入则走视觉推理 ——
                需配合视觉模型使用，如 ``LLMGeneralEngine(model="gemma4:12b")``
                （注意:gemma4:latest 在 ollama 下视觉损坏,会答"请提供图片",勿用）。
    
    Returns:
        - stream=False：完整回复（str）
        - stream=True：文本块迭代器（Iterator[str]）
    
    返回值：
      str | Iterator[str]
      普通值直接返回；图像、数组和张量返回引擎域文件引用，可传给后续引擎还原。
    
    执行约定：
      本域内串行完成加载、推理和资源释放；失败返回 execution_failed。
      call_id 可选，用于业务调用去重与取消；不传时采用内核 message_id。
      job_id、attempt、step 为可选审计字段。模型依赖与权重在实际调用时检查。
    """

    ENV = 'hf4-media'

    # _MODEL_NAME = "gemma4:31b"
    _MODEL_NAME = "qwen3.6:27b"          # 类默认(engines_settings 未配时兜底)
    _CFG_MODEL_KEY = "vision_model"       # 通用/编排(可吃图)走**视觉模型**(engines_settings 自读)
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
        images: Optional[list[str]] = None,
    ) -> str | Iterator[str]:
        """执行通用 LLM 推理。

        Args:
            prompt: 用户输入
            system: 系统提示词（可选）
            history: 对话历史（可选）格式：[{"role": "user/assistant", "content": "..."}]
            stream: 是否流式输出
            num_predict: 最大输出 token 数（可选，含 thinking token）
            images: 图片列表（base64 字符串或本地路径），传入则走视觉推理 ——
                    需配合视觉模型使用，如 ``LLMGeneralEngine(model="gemma4:12b")``
                    （注意:gemma4:latest 在 ollama 下视觉损坏,会答"请提供图片",勿用）。

        Returns:
            - stream=False：完整回复（str）
            - stream=True：文本块迭代器（Iterator[str]）
        """
        local_messages = []

        if system:
            local_messages.append({"role": "system", "content": system})

        if history:
            local_messages.extend(history)

        user_msg: dict = {"role": "user", "content": prompt}
        if images:
            user_msg["images"] = images   # ollama chat 按消息携带图片,视觉模型据此读图
        local_messages.append(user_msg)

        return super()._infer_impl(local_messages, stream=stream, num_predict=num_predict)
