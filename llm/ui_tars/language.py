"""UI-TARS language generation, independent from the released visual worker."""
import logging
from domains.engines.base import BaseModel
logger = logging.getLogger(__name__)


def language_model_class(dtype):
    import torch
    from transformers import Qwen2_5_VLForConditionalGeneration

    class EncodedVision(torch.nn.Module):
        # Keep official image-token scatter and multimodal RoPE; reuse completed visual features.
        def __init__(self):
            super().__init__()
            self.features = None

        @property
        def dtype(self):
            return dtype

        def forward(self, pixel_values, grid_thw=None):
            if self.features is None:
                raise RuntimeError('语言阶段缺少已完成的视觉特征')
            return self.features.to(pixel_values.device)

    class GenerationHead(torch.nn.Linear):
        def forward(self, hidden_states):
            return super().forward(hidden_states[:, -1:, :])

    class LanguageStage(Qwen2_5_VLForConditionalGeneration):
        _keys_to_ignore_on_load_unexpected = [r'visual\..*', r'model\.visual\..*']

        def __init__(self, config):
            super().__init__(config)
            self.model.visual = EncodedVision()
            self.lm_head = GenerationHead(self.lm_head.in_features, self.lm_head.out_features, bias=False)

    return LanguageStage


class UITarsLanguageEngine(BaseModel):
    """官方语言解码器，自动均衡多卡。kwargs: features、inputs；返回generated和eos_ids。"""
    ENV = 'hf4-media'
    HEAVY_INFERENCE = True
    MODEL_PARALLEL = True
    VRAM_GB = 18.0

    def _load_impl(self, device_id=None):
        import torch
        from accelerate import init_empty_weights, infer_auto_device_map
        from accelerate.utils import get_balanced_memory
        from transformers import AutoConfig
        from .stage_common import snapshot_path, inference_dtype, memory_budget
        snapshot = snapshot_path()
        dtype = inference_dtype(torch)
        cls = language_model_class(dtype)
        with init_empty_weights():
            empty = cls(AutoConfig.from_pretrained(snapshot, local_files_only=True))
            empty.tie_weights()
        available = {i: n for i, n in memory_budget(torch).items() if n > 0}
        size = sum(p.numel() * torch.tensor([], dtype=dtype).element_size() for p in empty.parameters())
        if sum(available.values()) < size + 1024**3:
            raise RuntimeError(f'UI-TARS语言阶段显存不足；budget_bytes={available}，weight_bytes={size}')
        balanced = get_balanced_memory(empty, max_memory=available, dtype=dtype,
                                      no_split_module_classes=empty._no_split_modules)
        balanced['cpu'] = 0
        mapping = infer_auto_device_map(empty, max_memory=balanced, dtype=dtype,
                                        no_split_module_classes=empty._no_split_modules)
        if any(device in ('cpu', 'disk') for device in mapping.values()):
            raise RuntimeError('UI-TARS语言阶段均衡分片无法放入GPU，拒绝CPU/disk推理')
        del empty
        logger.info('语言阶段均衡分片 %s', mapping, extra={'layer': 'ENGINES', 'component': type(self).__name__})
        self.model = cls.from_pretrained(str(snapshot), torch_dtype=dtype, device_map=mapping,
                                        attn_implementation='sdpa', local_files_only=True,
                                        use_safetensors=True,
                                        key_mapping=cls._checkpoint_conversion_mapping).eval()
        self._model_source = 'UI-TARS-1.5 official language decoder (balanced)'
        self._model_cache_path = str(snapshot)

    def _infer_impl(self, features, inputs):
        import torch
        from .stage_common import generation_budget
        config = getattr(self.model.config, 'text_config', self.model.config)
        head_dim = getattr(config, 'head_dim', None) or config.hidden_size // config.num_attention_heads
        kv_bytes = {}
        for layer in self.model.model.language_model.layers:
            for projection in (layer.self_attn.k_proj, layer.self_attn.v_proj):
                device_id = projection.weight.device.index
                if projection.weight.device.type != 'cuda':
                    raise RuntimeError('UI-TARS语言阶段KV预算要求GPU执行')
                kv_bytes[device_id] = kv_bytes.get(device_id, 0) + (
                    config.num_key_value_heads * head_dim * projection.weight.element_size())
        free = {device: torch.cuda.mem_get_info(device)[0] for device in kv_bytes}
        input_tokens = inputs['input_ids'].shape[1]
        max_new_tokens = generation_budget(config.max_position_embeddings, input_tokens, kv_bytes, free)
        logger.info('自动生成预算：输入=%s，上下文=%s，最大输出=%s', input_tokens, config.max_position_embeddings, max_new_tokens, extra={'layer': 'ENGINES', 'component': type(self).__name__})
        self.model.model.visual.features = features
        device = self.model.get_input_embeddings().weight.device
        inputs = {key: value.to(device) for key, value in inputs.items()}
        try:
            with torch.inference_mode():
                generated = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False).cpu()
            eos = self.model.generation_config.eos_token_id
            return {'generated': generated, 'eos_ids': eos if isinstance(eos, list) else [eos]}
        finally:
            self.model.model.visual.features = None
