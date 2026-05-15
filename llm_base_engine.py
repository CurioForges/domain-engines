from .base import BaseModel
from typing import Optional, Iterator
import ollama
from src.common import logger, get_config


class LLMBaseEngine(BaseModel):
    """Ollama 本地 LLM 基础引擎。

    完全由引擎控制：
    - 连接管理（自动检测 Ollama 服务）
    - 模型选择（固定为配置的模型名）

    用户只需：传入消息 → 获取回复
    """

    # 内部配置（外部不可改动）
    _MODEL_NAME = "qwen3.5:4b"
    _THINK = True  # 子类设为 False 可关闭 Qwen3 推理模式

    @classmethod
    def _get_ollama_host(cls) -> str:
        return get_config().get("ollama", {}).get("host", "http://localhost:11434")

    # 推理参数 - 为翻译/文本处理优化
    _INFERENCE_PARAMS = {
        "temperature": 0.3,   # 低温度保证翻译准确性
        "top_p": 0.9,
        "num_ctx": 4096,      # 上下文长度
    }

    def __init__(self, model: Optional[str] = None):
        """初始化 Ollama 推理引擎。

        Args:
            model: 模型名称（None=使用默认 qwen2.5:7b）
        """
        super().__init__()
        self.model_name = model if model else self._MODEL_NAME
        self.device = "ollama"
        # 运行时降级标志：_THINK=True 时尝试开启，若模型不支持则自动降为 False
        self._think_enabled: bool = self._THINK

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        """验证 Ollama 服务可用且目标模型已加载。"""
        ollama_host = self._get_ollama_host()
        local_client = ollama.Client(host=ollama_host)

        # 检查服务连通性
        try:
            local_models = local_client.list()
        except Exception as e:
            raise RuntimeError(
                f"Cannot connect to Ollama at {ollama_host}.\n"
                f"Make sure Ollama is running: ollama serve\n"
                f"Error: {e}"
            )

        # 检查目标模型是否已下载
        local_available = [m.model for m in local_models.models if m.model]
        local_match = any(
            self.model_name in m or m.startswith(self.model_name.split(":")[0])
            for m in local_available
        )
        if not local_match:
            raise RuntimeError(
                f"Model '{self.model_name}' not found in Ollama.\n"
                f"Available: {local_available}\n"
                f"Download: ollama pull {self.model_name}"
            )

        # self.model 存储 client 实例（符合基类规范）
        self.model = local_client

        # 预热：触发模型加载进显存，消除第一次推理的冷启动延迟
        local_client.chat(
            model=self.model_name,
            messages=[{"role": "user", "content": "hi"}],
            options={"num_predict": 1},
            think=False,
        )
        self._model_source = str(self.model_name)
        # Ollama 模型仓储路径由 ollama 服务端统一管理，当前进程无法可靠解析具体权重目录。
        self._model_cache_path = None

    def _infer_impl(
        self,
        messages: list[dict],
        stream: bool = False,
        temperature: Optional[float] = None,
        num_ctx: Optional[int] = None,
        num_predict: Optional[int] = None,
    ) -> str | Iterator[str]:
        """执行 LLM 推理。

        Args:
            messages: 对话消息列表，格式同 OpenAI
                      [{"role": "user", "content": "..."}]
            stream: 是否流式输出
            temperature: 温度（可选，覆盖默认值）
            num_ctx: 上下文长度（可选，覆盖默认值）
            num_predict: 最大输出 token 数（可选，含 thinking token）

        Returns:
            - stream=False：完整回复文本（str）
            - stream=True：文本块迭代器（Iterator[str]）
        """
        local_options = {
            "temperature": temperature if temperature is not None else self._INFERENCE_PARAMS["temperature"],
            "top_p": self._INFERENCE_PARAMS["top_p"],
            "num_ctx": num_ctx if num_ctx is not None else self._INFERENCE_PARAMS["num_ctx"],
        }
        if num_predict is not None:
            local_options["num_predict"] = num_predict

        if stream:
            return self._stream_impl(messages, local_options)

        try:
            local_response = self.model.chat(
                model=self.model_name,
                messages=messages,
                options=local_options,
                think=self._think_enabled,
            )
        except Exception as exc:
            if self._think_enabled and "does not support thinking" in str(exc):
                logger.warning(
                    "模型不支持思考模式，降级为普通推理 model=%s",
                    self.model_name,
                    layer="ENGINE",
                    component="LLMBaseEngine",
                )
                self._think_enabled = False
                local_response = self.model.chat(
                    model=self.model_name,
                    messages=messages,
                    options=local_options,
                    think=False,
                )
            else:
                raise
        return local_response.message.content or ""

    def _stream_impl(self, messages: list[dict], options: dict) -> Iterator[str]:
        """流式推理内部实现。"""
        try:
            local_chunks = self.model.chat(
                model=self.model_name,
                messages=messages,
                options=options,
                stream=True,
                think=self._think_enabled,
            )
        except Exception as exc:
            if self._think_enabled and "does not support thinking" in str(exc):
                logger.warning(
                    "模型不支持思考模式，降级为普通推理 model=%s",
                    self.model_name,
                    layer="ENGINE",
                    component="LLMBaseEngine",
                )
                self._think_enabled = False
                local_chunks = self.model.chat(
                    model=self.model_name,
                    messages=messages,
                    options=options,
                    stream=True,
                    think=False,
                )
            else:
                raise
        for local_chunk in local_chunks:
            yield local_chunk.message.content or ""

    def _release_resources(self) -> None:
        """释放资源：发送 keep_alive=0 请求让 Ollama 服务端卸载模型显存。"""
        local_model = self.model_name
        if not local_model or self.model is None:
            return

        try:
            self.model.generate(model=local_model, prompt="", keep_alive=0)
            logger.info(
                "已卸载 Ollama 运行模型 model=%s",
                local_model,
                layer="ENGINE",
                component="LLMBaseEngine",
            )
        except Exception as exc:
            logger.warning(
                "卸载 Ollama 运行模型异常 model=%s err=%s",
                local_model,
                exc,
                layer="ENGINE",
                component="LLMBaseEngine",
            )
