"""向量引擎，与聊天引擎共用协议选择、鉴权及本机模型生命周期。"""
from __future__ import annotations

from typing import Optional


from ..base import BaseModel
from domains.engines.config.llm_config import configured_model, ollama_host
from .client import LLMClient


class EmbeddingEngine(BaseModel):
    """Ollama 向量引擎:批量文本 → L2 归一化向量矩阵(np.ndarray)。
    
    生命周期与 LLMBaseEngine 同构(with 进出 = 载入/释放;载入验证服务与模型;
    释放 keep_alive=0 卸载并轮询确认显存归还)。infer 语义:
      infer(texts: list[str]) -> np.ndarray  形状 (N, D),已按行 L2 归一化
      (调用方点积即余弦);texts 为空返回形状 (0,) 的空数组。
    
    接口地址：engines.EmbeddingEngine
    
    输入（data 为 JSON 对象）：
      init：构造参数对象，可省略。
      kwargs：推理参数对象，按下方参数填写。
      args：位置参数数组，可省略；与 kwargs 对应同一套推理参数，不重复填写。
    
    构造参数（data.init）：
      model：Optional[str]；可省略，默认 None。
      host：str；可省略，默认 ''。
    
    推理参数（data.kwargs）：
      texts：list[str]；必填。
    
    参数与结果说明：
    批量向量化 → L2 归一化矩阵(np.ndarray);texts 为空返回空数组。
    
    返回值：
      原引擎推理结果；具体结构见下方说明。
      普通值直接返回；图像、数组和张量返回引擎域文件引用，可传给后续引擎还原。
    
    执行约定：
      本域内串行完成加载、推理和资源释放；失败返回 execution_failed。
      call_id 可选，用于业务调用去重与取消；不传时采用内核 message_id。
      job_id、attempt、step 为可选审计字段。模型依赖与权重在实际调用时检查。
    """

    ENV = 'hf4-media'
    MODEL_PARALLEL = True   # 本地 Ollama 客户端：跨卡分片由服务端负责，不按卡复制

    _MODEL_NAME = "qwen3-embedding:0.6b"      # 与旧 news_collect._EMB_MODEL 一致
    def __init__(self, model: Optional[str] = None,
                 host: str = ""):
        super().__init__()
        self.model_name = model or configured_model('embedding_model', self._MODEL_NAME)
        self.device = "ollama"
        self._ollama_host = (host or ollama_host()).rstrip("/")

    def _get_ollama_host(self) -> str:
        return self._ollama_host

    def _describe_model(self) -> str:
        """开始行的"什么+在哪":向量模型跑在 ollama 服务端,host 比本地 device 有意义。"""
        return f"{self.model_name} @ {self._ollama_host}"

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        self.model = LLMClient(self._get_ollama_host())
        try:
            self.model.prepare(self.model_name, embedding=True)
        except Exception:
            self.model.close(self.model_name)
            self.model = None
            raise
        self.device = self.model.protocol
        self._model_source = str(self.model_name)
        self._model_cache_path = None

    def _infer_impl(self, texts: list[str]):
        """批量向量化 → L2 归一化矩阵(np.ndarray);texts 为空返回空数组。"""
        import numpy as np
        if not texts:
            return np.zeros((0,), dtype="float32")
        embs = np.array(self.model.embed(self.model_name, texts), dtype="float32")
        return embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9)

    def _release_resources(self) -> None:
        if self.model is not None:
            self.model.close(self.model_name)
