"""H3 编码阶段的两个重引擎(h3 专属环境,子进程):文本/视觉编码、关键帧 VAE 编码。

H3TextEncodeEngine:Qwen3-VL-32B(Comfy int8,只存 50 层)按层铺满双卡,跑官方 ``text_encoder`` 子步骤
  (fl2va 时官方步骤会把关键帧作为视觉块送进视觉塔)。**非官方处只有两点**:
  ① 语言模型最终 norm 换成恒等 → 最后一层输出即第 50 层未归一化隐状态(H3 要的条件;ComfyUI 同样不做最终 norm);
  ② 替换 diffusers 模块级 ``get_qwen3vl_prompt_embeds``:官方版在层数 ≤ 50 时报错(防"截断后最后一层已过 norm"),
     这里改为校验"恰好 50 层且 norm 已是恒等"后取 last_hidden_state;输入构造逐行照搬官方。
  已对拍 ComfyUI:token 序列完全一致、输出余弦 0.99997;视觉塔同权重两边 fp32 对拍 0.99988(bf16 口径差属精度)。
H3KeyframeEncodeEngine:视频 VAE(官方 fp32)跑官方 ``vae_encoder`` 子步骤,把关键帧编成条件潜变量。

模块顶层只有类定义(主环境要能 import 引擎类);重依赖全部在方法内导入。
"""
from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)

from ...base import BaseModel

_KW = {"extra": {"layer": "ENGINES", "component": "H3Encode"}}
_TE_LAYERS = 50


def _load_text_encoder():
    """Comfy int8 编码器 → transformers Qwen3VLForConditionalGeneration,两卡按层切分(卡 0:嵌入 + 视觉塔 + 前 23 层)。"""
    import json

    import torch
    from accelerate import dispatch_model, init_empty_weights
    from accelerate.utils import set_module_tensor_to_device
    from safetensors import safe_open
    from torch import nn
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    from . import _common as C
    from .kitchen_linear import KitchenInt8Linear, parse_quant

    f = safe_open(str(C.comfy_path("te")), framework="pt", device="cpu")
    meta = json.loads((f.metadata() or {}).get("minimax_h3_te", "{}"))
    if meta.get("num_hidden_layers") != _TE_LAYERS or meta.get("output") != "unnormalized_hidden_after_layer_50":
        raise ValueError(f"编码器文件不是 H3 截断版(元数据 {meta})")
    cfg = Qwen3VLConfig.from_pretrained(str(C.base_dir() / "text_encoder"))
    cfg.text_config.num_hidden_layers = _TE_LAYERS
    with init_empty_weights():
        model = Qwen3VLForConditionalGeneration(cfg)
    model.model.language_model.norm = nn.Identity()          # 非官方处 ①
    model.lm_head = nn.Identity()                             # 不用词表头(官方同样不用)
    two = C.dual_gpu()                                       # 非双卡:权重留 CPU,按需流式上卡(见文末)
    dm = {"model.visual": 0, "model.language_model.embed_tokens": 0, "model.language_model.rotary_emb": 0,
          "model.language_model.norm": 1, "lm_head": 1}
    for i in range(_TE_LAYERS):
        dm[f"model.language_model.layers.{i}"] = 0 if i < 23 else 1

    def _dev(name: str) -> str:
        best = max((m for m in dm if name == m or name.startswith(m + ".")), key=len, default=None)
        if best is None:
            raise KeyError(f"device_map 未覆盖 {name}")
        return f"cuda:{dm[best]}" if two else "cpu"

    def _target(key: str) -> Optional[str]:
        if key.startswith("visual."):
            return "model." + key
        if key.startswith("model."):
            return "model.language_model." + key[len("model."):]
        return None

    keys = set(f.keys())
    done: set[str] = set()
    for src in sorted(k[: -len(".comfy_quant")] for k in keys if k.endswith(".comfy_quant")):
        tgt = _target(src)
        if tgt is None:
            raise KeyError(f"无法映射的量化层 {src}")
        b = f.get_tensor(src + ".bias") if src + ".bias" in keys else None
        dev = _dev(tgt)
        mod = KitchenInt8Linear(f.get_tensor(src + ".weight").to(dev), f.get_tensor(src + ".weight_scale").to(dev),
                                b.to(dev) if b is not None else None, parse_quant(f.get_tensor(src + ".comfy_quant")))
        parent, _, leaf = tgt.rpartition(".")
        setattr(model.get_submodule(parent), leaf, mod)
        done |= {src + s for s in (".weight", ".weight_scale", ".comfy_quant", ".bias")}
    for k in sorted(keys - done):
        tgt = _target(k)
        if tgt is None:
            raise KeyError(f"编码器文件里有未映射的键:{k}")
        t = f.get_tensor(k)
        set_module_tensor_to_device(model, tgt, _dev(tgt), value=t, dtype=t.dtype)
    left = [n for n, p in model.named_parameters() if p.is_meta] + [n for n, b in model.named_buffers() if b.is_meta]
    if left:
        raise RuntimeError(f"编码器载入不完整,仍在 meta 上 {len(left)} 个,如 {left[:5]}")
    model.requires_grad_(False).eval()
    if two:
        return dispatch_model(model, device_map=dm)
    # 单卡官方方式(diffusers MiniMax-H3 文档 Memory 节,消费级卡配方):权重在主机内存,对 text_encoder.model 逐层流式按需上卡
    from diffusers.hooks import apply_group_offloading
    apply_group_offloading(model.model, onload_device=torch.device("cuda", 0), offload_device=torch.device("cpu"),
                           offload_type="leaf_level", use_stream=True)
    return model


def _prompt_embeds_truncated(text_encoder, processor, token_ids, vision_inputs=None,
                             text_encoder_layer: int = 50, device=None, dtype=None):
    """官方 ``get_qwen3vl_prompt_embeds`` 的截断版(非官方处 ②):只把层数检查改为"恰好 50 层且最终 norm 是恒等",
    取 last_hidden_state;输入构造逐行照搬官方(diffusers 0.40 modular_pipelines/minimax_h3/encoders.py)。"""
    import torch
    from torch import nn

    n = text_encoder.config.text_config.num_hidden_layers
    if n != text_encoder_layer or not isinstance(text_encoder.model.language_model.norm, nn.Identity):
        raise ValueError(f"截断编码器要求恰好 {text_encoder_layer} 层且最终 norm 为恒等(当前 {n} 层,"
                         f"norm={type(text_encoder.model.language_model.norm).__name__})")
    input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
    mm_token_type_ids = torch.tensor(processor.create_mm_token_type_ids([token_ids]), dtype=torch.long, device=device)
    vision_kwargs = {}
    for name, value in (vision_inputs or {}).items():
        vision_kwargs[name] = value.to(device, text_encoder.dtype) if name.startswith("pixel_") else value.to(device)
    outputs = text_encoder.model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                                 mm_token_type_ids=mm_token_type_ids, use_cache=False, **vision_kwargs)
    return outputs.last_hidden_state.to(device=device, dtype=dtype)


class H3TextEncodeEngine(BaseModel):
    """文本/视觉编码:PipelineState(含 prompt;fl2va 另含 keyframes)→ 加上 prompt_embeds / text_token_tags(CPU)。"""

    HEAVY_INFERENCE = True
    ENV = "h3"
    VRAM_GB = 26.0      # 实测两卡 13.1 / 12.4G;声明值超单卡容量 = 模型并行标记(自管双卡,不可按卡复制)
    MODEL_PARALLEL = True   # 双卡时按层切分,不可由批量层按卡复制

    def __init__(self, device_id: Optional[int] = None) -> None:
        super().__init__()
        if device_id not in (None, 0):
            logger.warning("H3TextEncodeEngine:忽略 device_id=%s——本引擎按层铺满双卡,执行设备固定 cuda:0",
                           device_id, **_KW)
        self.device = "cuda:0"

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        from transformers import AutoTokenizer, Qwen3VLProcessor
        from diffusers.modular_pipelines.minimax_h3 import encoders

        from . import _common as C
        from ...base import hf_offline

        C.ensure_weights(need_te=True)
        encoders.get_qwen3vl_prompt_embeds = _prompt_embeds_truncated        # 非官方处 ②(各 step 按名字调用)
        with hf_offline():
            self.model = {"text_encoder": _load_text_encoder(),
                          "tokenizer": AutoTokenizer.from_pretrained(str(C.base_dir() / "tokenizer")),
                          "processor": Qwen3VLProcessor.from_pretrained(str(C.base_dir() / "processor"))}
        self._model_source = str(C.comfy_path("te"))

    def _infer_impl(self, state: Any, workflow: str, prompt: str) -> Any:
        from . import _common as C

        pipe = C.sub_pipeline(workflow, C.STEPS[workflow]["enc"])
        pipe.update_components(**self.model)
        state = pipe(state=state, prompt=prompt)
        C.state_to(state, "cpu")
        return state


class H3KeyframeEncodeEngine(BaseModel):
    """关键帧 / 参考 VAE 编码:PipelineState(fl2va 的 keyframes,或 ref2va 的 normalized_references)→ 加上 condition_latents(CPU)。
    ref2va 的官方编码步骤还要 audio_vae(参考视频的音轨 / 独立参考音频要编码,且统计量总会读取),故一并载入。"""

    HEAVY_INFERENCE = True
    ENV = "h3"
    VRAM_GB = 11.6      # 视频 VAE fp32 权重约 10.4G(编码器部分只有 0.18B 参数;以后可改为只载编码器)+ 音频 VAE 0.6G
    MODEL_PARALLEL = True   # 双卡时与文本编码器共用跨双卡布局,不可由批量层按卡复制

    def __init__(self) -> None:
        super().__init__()
        self.device = "cuda:0"

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio

        from . import _common as C
        from ...base import hf_offline

        C.ensure_weights(need_vae=True)
        with hf_offline():
            self.model = AutoencoderKLMiniMaxH3.from_pretrained(str(C.base_dir() / "vae")).requires_grad_(False).eval()
            self.audio_vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(str(C.base_dir() / "audio_vae")) \
                .requires_grad_(False).eval()
        if C.dual_gpu():
            self.model.to(self.device)
        else:                       # 单卡官方方式(文档 Memory 节 12–16G 配方):视频 VAE 逐层卸载、不开流式
            import torch
            self.model.enable_group_offload(onload_device=torch.device("cuda", 0), offload_device=torch.device("cpu"),
                                            offload_type="leaf_level")
        self.audio_vae.to(self.device)
        self._model_source = str(C.base_dir() / "vae")

    def _infer_impl(self, state: Any, workflow: str) -> Any:
        from . import _common as C

        pipe = C.sub_pipeline(workflow, C.STEPS[workflow]["kf"])
        comps = {"vae": self.model}
        if workflow == "ref2va":
            comps["audio_vae"] = self.audio_vae
        pipe.update_components(**comps)
        state = pipe(state=state)
        C.state_to(state, "cpu")
        return state
