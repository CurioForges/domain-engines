"""Ollama 向量引擎 —— 与 LLMBaseEngine 同规范的 embedding 引擎。

存在理由:此前 news_collect 手写裸 httpx 打 /api/embed,与 llm_base(走 ollama
客户端 + 内建重试 + keep_alive=0 资源回收)是两条各自为政的 ollama 访问路。
本引擎把 embedding 收编进 BaseModel/ollama 统一规范:连接管理、500 瞬态重试、
卸载回收全部对齐 llm_base;调用方(news_collect)改用它,ollama 访问只剩一条路。
"""
from __future__ import annotations

import time
from typing import Optional

import ollama

from atelier_core.core import logger
from ..base import BaseModel
from .llm_base import ollama_host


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

    _MODEL_NAME = "qwen3-embedding:0.6b"      # 与旧 news_collect._EMB_MODEL 一致
    _OLLAMA_RETRY_ATTEMPTS = 3                # 与 llm_base 同:500 瞬态错误重试次数
    _OLLAMA_RETRY_DELAY_S = 2.0

    def __init__(self, model: Optional[str] = None,
                 host: str = ""):
        super().__init__()
        self.model_name = model if model else self._MODEL_NAME
        self.device = "ollama"
        self._ollama_host = (host or ollama_host()).rstrip("/")

    def _get_ollama_host(self) -> str:
        return self._ollama_host

    def _describe_model(self) -> str:
        """开始行的"什么+在哪":向量模型跑在 ollama 服务端,host 比本地 device 有意义。"""
        return f"{self.model_name} @ {self._ollama_host}"

    def _ollama_embed_with_retry(self, client, texts: list[str]):
        """Ollama embed 调用,带瞬态错误重试(对齐 _ollama_chat_with_retry)。

        瞬态签名除 500/载入失败外,还含 runner 残端口路由(实录:keep_alive=0 卸载
        后 ollama 调度器仍把请求转发到已死的 runner 端口,"dial tcp …:53615 connection
        refused" 包装成 400 返回——重试即让 ollama 重拉 runner,一次即愈)。"""
        last_exc: Exception | None = None
        for attempt in range(self._OLLAMA_RETRY_ATTEMPTS):
            try:
                return client.embed(model=self.model_name, input=texts)
            except Exception as exc:  # noqa: BLE001
                s = str(exc)
                sl = s.lower()
                if ("500" in s or "model failed to load" in sl
                        or "connection refused" in sl or "connectex" in sl
                        or "dial tcp" in sl):
                    last_exc = exc
                    if attempt < self._OLLAMA_RETRY_ATTEMPTS - 1:
                        logger.warning(
                            "Ollama embed 瞬态错误,%.1fs 后重试 (%d/%d) err=%s",
                            self._OLLAMA_RETRY_DELAY_S, attempt + 1,
                            self._OLLAMA_RETRY_ATTEMPTS, exc,
                            layer="ENGINES", component="EmbeddingEngine")
                        time.sleep(self._OLLAMA_RETRY_DELAY_S)
                        continue
                raise
        raise last_exc  # type: ignore[misc]

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        """验证 Ollama 服务可用且向量模型已下载(与 LLMBaseEngine 同款连通性/模型检查)。"""
        host = self._get_ollama_host()
        client = ollama.Client(host=host)
        try:
            models = client.list()
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(
                f"无法连接 Ollama @ {host}(确认 ollama 已运行,或 ollama_host 指向正确地址)。\n"
                f"Error: {e}")
        available = [m.model for m in models.models if m.model]
        if not any(self.model_name in m or m.startswith(self.model_name.split(":")[0])
                   for m in available):
            raise RuntimeError(
                f"向量模型 '{self.model_name}' 未在 Ollama 中找到。\n"
                f"可用:{available}\n下载:ollama pull {self.model_name}")
        self.model = client                    # 存 client(符合基类:self.model=推理句柄)
        # 预热:触发向量模型加载进显存,消除首次 embed 冷启动(对齐 LLMBaseEngine 载入预热;
        # 也让载入耗时口径一致,并保证 release 卸载的是确已载入的模型,不做空载空卸)。
        self._ollama_embed_with_retry(client, ["warmup"])
        self._model_source = str(self.model_name)
        self._model_cache_path = None

    def _infer_impl(self, texts: list[str]):
        """批量向量化 → L2 归一化矩阵(np.ndarray);texts 为空返回空数组。"""
        import numpy as np
        if not texts:
            return np.zeros((0,), dtype="float32")
        resp = self._ollama_embed_with_retry(self.model, texts)
        embs = np.array(resp.embeddings, dtype="float32")
        return embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9)

    def _release_resources(self) -> None:
        """释放:keep_alive=0 卸载向量模型,轮询 ps() 确认显存真正归还(对齐 LLMBaseEngine)。

        本系统按显存极限调校,**必须主动卸载**,别被"0.6b 很小"骗了:
          · 批量标题当输入,激活/KV 一叠加占用不小,不是基座权重那点;
          · 无人值守时一天才调一次——保持温热给不了复用(ollama keep_alive 仅 5min,
            离下次调用差 24h),唯一效果是白占显存;
          · embed(N01)之后紧跟长链重型任务(curator/director 27b、TTS、slide),
            向量模型不及时腾位,下游极可能爆显存。
        轮询非"每次卡 30s":模型一从 ps() 消失即 break(小模型通常 <1s),30s 仅为
        卡死兜底(卡死是 ollama 连接问题,由 ollama_host 修,不该显存管理背锅)。"""
        local_model = self.model_name
        if not local_model or self.model is None:
            return
        try:
            self.model.generate(model=local_model, prompt="", keep_alive=0)
        except Exception as exc:  # noqa: BLE001
            logger.warning("卸载 Ollama 向量模型异常 model=%s err=%s", local_model, exc,
                           layer="ENGINES", component="EmbeddingEngine")
            return
        deadline = time.time() + 30
        while time.time() < deadline:
            try:
                running = {m.model for m in (self.model.ps().models or []) if m.model}
                if not any(r.startswith(local_model.split(":")[0]) for r in running):
                    break
            except Exception:  # noqa: BLE001
                break
            time.sleep(0.5)
        logger.info("已卸载 Ollama 向量模型 model=%s", local_model,
                    layer="ENGINES", component="EmbeddingEngine")
