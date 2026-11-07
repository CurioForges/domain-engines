"""LLM 基础引擎；协议、鉴权与本机卸载由公共 LLMClient 管理。"""
from ..base import BaseModel
from typing import Optional, Iterator
from .client import LLMClient


# 引擎侧配置快照(engines_settings):调用点(runner 按 job / 装配)prime 一次,LLM 引擎构造时
# **自读**(host/模型默认),不再每处手传——治"设置页填了但引擎不读"。空值忽略(保留兜底)。
from domains.engines.config.llm_config import _ENGINE_CFG, prime_engine_config, configured_model, ollama_host


class LLMBaseEngine(BaseModel):
    """LLM 基础引擎，支持本机 Ollama 原生接口与 OpenAI 兼容接口。
    
    完全由引擎控制：
    - 连接管理（自动检测 Ollama 服务）
    - 模型选择（固定为配置的模型名）
    
    用户只需：传入消息 → 获取回复
    
    接口地址：engines.LLMBaseEngine
    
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
      messages：list[dict]；必填。
      stream：bool；可省略，默认 False。
      temperature：Optional[float]；可省略，默认 None。
      num_ctx：Optional[int]；可省略，默认 None。
      num_predict：Optional[int]；可省略，默认 None。
    
    参数与结果说明：
    执行 LLM 推理。
    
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
    
    返回值：
      str | Iterator[str]
      普通值直接返回；图像、数组和张量返回引擎域文件引用，可传给后续引擎还原。
    
    执行约定：
      本域内串行完成加载、推理和资源释放；失败返回 execution_failed。
      call_id 可选，用于业务调用去重与取消；不传时采用内核 message_id。
      job_id、attempt、step 为可选审计字段。模型依赖与权重在实际调用时检查。
    """

    ENV = 'hf4-media'
    # 本地 Ollama 引擎：模型跨卡分片由 Ollama 负责，本引擎只是一个客户端 ——
    # 不按卡复制实例；批量按顺序在单实例上执行（语义流依赖同一实例的历史）。
    MODEL_PARALLEL = True

    # 内部配置（外部不可改动）
    _MODEL_NAME = "qwen3.5:4b"
    _CFG_MODEL_KEY: Optional[str] = None  # 非空=构造 model 缺省时从 engines_settings 该键自读(见 _ENGINE_CFG)
    _THINK = True  # 子类设为 False 可关闭 Qwen3 推理模式
    def _get_ollama_host(self) -> str:
        return self._ollama_host

    def _describe_model(self) -> str:
        """开始行的"什么+在哪":ollama 模型跑在服务端,host 比本地 device 有意义。"""
        return f"{self.model_name} @ {self._ollama_host}"

    # 推理参数 - 为翻译/文本处理优化
    _INFERENCE_PARAMS = {
        "temperature": 0.3,   # 低温度保证翻译准确性
        "top_p": 0.9,
        "num_ctx": 4096,      # 上下文长度
    }

    def __init__(self, model: Optional[str] = None, host: str = ""):
        """初始化 Ollama 推理引擎。

        Args:
            model: 模型名称(None=使用类默认)
            host: Ollama 服务地址(调用方从 engines_settings 注入;空=库内兜底源)
        """
        super().__init__()
        # 模型取值链:显式 model 参数 > engines_settings(_CFG_MODEL_KEY 自读)> 类默认 _MODEL_NAME
        self.model_name = (model or (_ENGINE_CFG.get(self._CFG_MODEL_KEY) if self._CFG_MODEL_KEY else None)
                           or self._MODEL_NAME)
        self.device = "ollama"
        self._ollama_host = (host or ollama_host()).rstrip("/")

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        self.model = LLMClient(self._get_ollama_host())
        try:
            self.model.prepare(self.model_name)
        except Exception:
            self.model.close(self.model_name)
            self.model = None
            raise
        self.device = self.model.protocol
        self._model_source = str(self.model_name)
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

        return self.model.chat(self.model_name, messages, options=local_options,
                               think=self._THINK)

    def _stream_impl(self, messages: list[dict], options: dict) -> Iterator[str]:
        yield from self.model.chat(self.model_name, messages, options=options,
                                   think=self._THINK, stream=True)

    def _unload_all_running(self, timeout: float = 30.0) -> None:
        if self.model is not None:
            self.model.unload(timeout=timeout)

    def _release_resources(self) -> None:
        if self.model is not None:
            self.model.close(self.model_name)
