"""SentenceSegmentEngine:语言无关分句引擎(SaT / wtpsplit,**只用官方 split() 调用**)。

用途:把文本切成句——语言无关(不传语言码)、不依赖标点(``-sm`` 模型在无标点/无大小写文本上训练过)。
供 S03 原文断句、S05 配音按句合成等调用方使用(本引擎不含任何管线逻辑)。

选型与边界(2026-09-14 官方接口评测,详见 memory project_s03_asr_sentence_break):
- 默认 ``sat-12l-sm``(官方评分最高);官方默认 ``split(text)``(-sm 阈值 0.25)在 39 句长译文上切点 100% 落句界、带/删标点一致。
- **只做句级**:官方长度约束(``max_length`` 严格 → 无句界即劈词;先验只会合并句子)切不出分句级,且违背"切点正确 > 字数"
  原则 → **不暴露长度参数**。只暴露官方 ``threshold``(越高越保守)。

契约:
- 输入 ``str`` 或 ``list[str]``;类型/阈值非法 → 显式抛错(官方 ``split(123)`` 会静默返回生成器,不能透传)。
- 输出每段 ``{"text", "start", "end"}``,``text == 原文[start:end]``。官方默认会按输入换行切段并**丢弃换行符**,
  故返回原文偏移、并校验"段间缝隙只允许空白/换行、段内容逐字取自原文"——违反即抛错,保证切点可无损映射回原文。
- 权重经基类 ``load_local_first``(本地优先;SaT 构造拉 ``facebookAI/xlm-roberta-base`` 分词器 + 模型,均走 HF 缓存)。
"""
from __future__ import annotations

import logging
from typing import Any, Optional, Union

logger = logging.getLogger(__name__)
from ..base import BaseModel, load_local_first

_DEFAULT_MODEL = "sat-12l-sm"


class SentenceSegmentEngine(BaseModel):
    """SaT 分句:``infer(texts, threshold=None)`` → 每条文本的 ``[{"text","start","end"}, ...]``。
    
    接口地址：engines.SentenceSegmentEngine
    
    输入（data 为 JSON 对象）：
      init：构造参数对象，可省略。
      kwargs：推理参数对象，按下方参数填写。
      args：位置参数数组，可省略；与 kwargs 对应同一套推理参数，不重复填写。
    
    构造参数（data.init）：
      device_id：Optional[int]；可省略，默认 None。
      model_name：str；可省略，默认 _DEFAULT_MODEL。
    
    推理参数（data.kwargs）：
      texts：Union[str, list[str]]；必填。
      threshold：Optional[float]；可省略，默认 None。
    
    参数与结果说明：
    ``texts`` 为 str → 返回该文本的段列表;为 list[str] → 逐条返回段列表(原序)。
    ``threshold``=None 用官方模型默认(-sm 0.25);给定须在 (0,1) 开区间。
    
    返回值：
      Union[list[dict[str, Any]], list[list[dict[str, Any]]]]
      普通值直接返回；图像、数组和张量返回引擎域文件引用，可传给后续引擎还原。
    
    执行约定：
      本域内串行完成加载、推理和资源释放；失败返回 execution_failed。
      call_id 可选，用于业务调用去重与取消；不传时采用内核 message_id。
      job_id、attempt、step 为可选审计字段。模型依赖与权重在实际调用时检查。
    """

    ENV = 'hf4-media'

    HEAVY_INFERENCE = True     # 载权重上 GPU(12l ~1.1G fp32,半精度运行):仅管线上下文可用(base 闸)
    VRAM_GB = 2.0              # 半精度权重 + 激活;< 单卡 → map_concurrent 可 per-card 复制

    def __init__(self, device_id: Optional[int] = None, model_name: str = _DEFAULT_MODEL) -> None:
        super().__init__()
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError(f"model_name 须为非空字符串,收到 {model_name!r}")
        self.model_name = model_name.strip()
        if device_id is not None:
            self.device = f"cuda:{device_id}" if device_id >= 0 else "cpu"

    # ── 加载 ──────────────────────────────────────────────────────────────────
    def _load_impl(self, device_id: Optional[str] = None) -> None:
        from wtpsplit import SaT

        dev = str(device_id if device_id is not None else self.device)
        sat = load_local_first(lambda: SaT(self.model_name), desc=f"SaT {self.model_name}")
        if dev.startswith("cuda"):
            sat.half().to(dev)                     # 官方 README 推荐 GPU 用法
        self.model = sat
        self._model_source = f"segment-any-text/{self.model_name}"
        logger.info("SentenceSegmentEngine 就绪 model=%s dev=%s", self.model_name, dev, extra={'layer': "ENGINES", 'component': "SentenceSegment"})

    # ── 推理 ──────────────────────────────────────────────────────────────────
    def _infer_impl(  # type: ignore[override]
        self,
        texts: Union[str, list[str]],
        threshold: Optional[float] = None,
    ) -> Union[list[dict[str, Any]], list[list[dict[str, Any]]]]:
        """``texts`` 为 str → 返回该文本的段列表;为 list[str] → 逐条返回段列表(原序)。
        ``threshold``=None 用官方模型默认(-sm 0.25);给定须在 (0,1) 开区间。"""
        if self.model is None:
            raise RuntimeError("SentenceSegmentEngine 未加载(请在上下文内调用)")
        single = isinstance(texts, str)
        if single:
            batch = [texts]
        elif isinstance(texts, (list, tuple)):
            batch = list(texts)
            bad = [i for i, t in enumerate(batch) if not isinstance(t, str)]
            if bad:
                raise TypeError(f"texts 第 {bad[:5]} 项不是 str(类型 {type(batch[bad[0]]).__name__})")
        else:
            raise TypeError(f"texts 须为 str 或 list[str],收到 {type(texts).__name__}")
        if threshold is not None:
            if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0.0 < float(threshold) < 1.0:
                raise ValueError(f"threshold 须在 (0,1) 开区间,收到 {threshold!r}")
        if not batch:
            return []

        kwargs = {} if threshold is None else {"threshold": float(threshold)}
        outs = list(self.model.split(batch, **kwargs))    # 批量入参返回生成器,取尽
        if len(outs) != len(batch):
            raise RuntimeError(f"SaT 返回条数 {len(outs)} ≠ 输入条数 {len(batch)}")
        result = [self._to_spans(t, segs) for t, segs in zip(batch, outs)]
        return result[0] if single else result

    @staticmethod
    def _to_spans(text: str, segments: list[str]) -> list[dict[str, Any]]:
        """段 → 原文偏移。段须按序逐字出自原文,段间缝隙只允许空白/换行(官方丢弃的换行),否则契约破坏抛错。"""
        spans: list[dict[str, Any]] = []
        cursor = 0
        for seg in segments:
            if seg == "":
                continue
            idx = text.find(seg, cursor)
            if idx < 0:
                raise RuntimeError(f"SaT 输出段无法在原文中按序定位: {seg[:40]!r}")
            gap = text[cursor:idx]
            if gap.strip():
                raise RuntimeError(f"SaT 输出跳过了非空白原文: {gap[:40]!r}")
            spans.append({"text": seg, "start": idx, "end": idx + len(seg)})
            cursor = idx + len(seg)
        if text[cursor:].strip():
            raise RuntimeError(f"SaT 输出未覆盖原文尾部: {text[cursor:cursor + 40]!r}")
        return spans
