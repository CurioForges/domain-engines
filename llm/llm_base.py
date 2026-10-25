"""Ollama 本地 LLM 基础引擎(自 src/engines/llm_base_engine.py 移植:
逻辑逐行一致;host 从旧全局 config 改为构造注入——运行时配置=域数据)。"""
from ..base import BaseModel
from typing import Optional, Iterator
import os
import time
import ollama
from atelier_core.core import logger


# 引擎侧配置快照(engines_settings):调用点(runner 按 job / 装配)prime 一次,LLM 引擎构造时
# **自读**(host/模型默认),不再每处手传——治"设置页填了但引擎不读"。空值忽略(保留兜底)。
from domains.engines.config.llm_config import _ENGINE_CFG, prime_engine_config, configured_model, ollama_host


class LLMBaseEngine(BaseModel):
    """Ollama 本地 LLM 基础引擎。
    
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

    # 内部配置（外部不可改动）
    _MODEL_NAME = "qwen3.5:4b"
    _CFG_MODEL_KEY: Optional[str] = None  # 非空=构造 model 缺省时从 engines_settings 该键自读(见 _ENGINE_CFG)
    _THINK = True  # 子类设为 False 可关闭 Qwen3 推理模式
    _OLLAMA_RETRY_ATTEMPTS = 3   # Ollama 500 瞬态错误最大重试次数
    _OLLAMA_RETRY_DELAY_S  = 2.0 # 每次重试前等待秒数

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
        # 运行时降级标志：_THINK=True 时尝试开启，若模型不支持则自动降为 False
        self._think_enabled: bool = self._THINK

    def _ollama_chat_with_retry(self, client, *, think: bool | None = None, **kwargs):
        """Ollama chat 调用，带瞬态错误重试和 thinking 自动降级。

        - 500 / "model failed to load" / runner 残端口路由(keep_alive 卸载后 ollama
          调度器把请求转发到已死 runner 端口,"dial tcp … connection refused" 包装成
          400 返回;重试即让 ollama 重拉 runner):等 _OLLAMA_RETRY_DELAY_S 后重试,
          最多 _OLLAMA_RETRY_ATTEMPTS 次。
        - "does not support thinking"：立即关闭 thinking 重试，不消耗延迟配额。
        """
        _think = self._think_enabled if think is None else think
        _last_exc: Exception | None = None
        for _attempt in range(self._OLLAMA_RETRY_ATTEMPTS):
            try:
                return client.chat(think=_think, **kwargs)
            except Exception as exc:
                _s = str(exc)
                if _think and "does not support thinking" in _s:
                    logger.warning(
                        "模型不支持思考模式，降级为普通推理 model=%s",
                        self.model_name, layer="ENGINES", component="LLMBaseEngine",
                    )
                    self._think_enabled = False
                    _think = False
                    continue  # 立即重试，不计入延迟重试次数
                _sl = _s.lower()
                if ("500" in _s or "model failed to load" in _sl
                        or "connection refused" in _sl or "connectex" in _sl
                        or "dial tcp" in _sl):
                    _last_exc = exc
                    if _attempt < self._OLLAMA_RETRY_ATTEMPTS - 1:
                        logger.warning(
                            "Ollama 瞬态错误，%.1fs 后重试 (%d/%d) err=%s",
                            self._OLLAMA_RETRY_DELAY_S,
                            _attempt + 1, self._OLLAMA_RETRY_ATTEMPTS, exc,
                            layer="ENGINES", component="LLMBaseEngine",
                        )
                        time.sleep(self._OLLAMA_RETRY_DELAY_S)
                        continue
                raise
        raise _last_exc  # type: ignore[misc]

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
        self._ollama_chat_with_retry(
            local_client,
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

        local_response = self._ollama_chat_with_retry(
            self.model,
            model=self.model_name,
            messages=messages,
            options=local_options,
        )
        return local_response.message.content or ""

    def _stream_impl(self, messages: list[dict], options: dict) -> Iterator[str]:
        """流式推理内部实现。"""
        local_chunks = self._ollama_chat_with_retry(
            self.model,
            model=self.model_name,
            messages=messages,
            options=options,
            stream=True,
        )
        for local_chunk in local_chunks:
            yield local_chunk.message.content or ""

    def _unload_all_running(self, timeout: float = 30.0) -> None:
        """卸载 Ollama 中所有正在运行的模型，轮询确认显存已释放。

        用于在加载大模型（如 27b）前强制清空 VRAM，防止 OOM。
        """
        if self.model is None:
            return
        try:
            running_models = [m.model for m in (self.model.ps().models or []) if m.model]
        except Exception as exc:
            logger.warning("_unload_all_running: ps() 失败 err=%s", exc,
                           layer="ENGINES", component="LLMBaseEngine")
            return

        for model_name in running_models:
            try:
                self.model.generate(model=model_name, prompt="", keep_alive=0)
                logger.info("_unload_all_running: 已发送卸载请求 model=%s", model_name,
                            layer="ENGINES", component="LLMBaseEngine")
            except Exception as exc:
                logger.warning("_unload_all_running: 卸载请求失败 model=%s err=%s",
                               model_name, exc, layer="ENGINES", component="LLMBaseEngine")

        # 轮询直到所有模型从 running list 消失
        _deadline = time.time() + timeout
        while time.time() < _deadline:
            try:
                still_running = [m.model for m in (self.model.ps().models or []) if m.model]
                if not still_running:
                    break
            except Exception:
                break
            time.sleep(0.5)

        logger.info("_unload_all_running: 显存已清空", layer="ENGINES", component="LLMBaseEngine")

    def _release_resources(self) -> None:
        """释放资源：发送 keep_alive=0 请求让 Ollama 卸载模型，轮询确认显存已释放。

        generate(keep_alive=0) 只在 response 发出后异步卸载，Python 这边不等它完成。
        用 ps() 轮询，确保后续 GPU 引擎（TTS 等）加载时显存真正可用。
        """
        local_model = self.model_name
        if not local_model or self.model is None:
            return

        try:
            self.model.generate(model=local_model, prompt="", keep_alive=0)
        except Exception as exc:
            logger.warning(
                "卸载 Ollama 运行模型异常 model=%s err=%s",
                local_model, exc,
                layer="ENGINES", component="LLMBaseEngine",
            )
            return

        # 轮询直到模型从 Ollama running list 消失（最多等 30s）
        _deadline = time.time() + 30
        while time.time() < _deadline:
            try:
                running = {m.model for m in (self.model.ps().models or []) if m.model}
                # Ollama model 名称可能带 digest 后缀，做前缀匹配
                if not any(r.startswith(local_model.split(":")[0]) for r in running):
                    break
            except Exception:
                break
            time.sleep(0.5)

        logger.info(
            "已卸载 Ollama 运行模型 model=%s",
            local_model,
            layer="ENGINES", component="LLMBaseEngine",
        )
