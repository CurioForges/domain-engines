"""UI-TARS visual encoding, with its own BaseModel worker lifecycle."""
import json
from domains.engines.base import BaseModel


class UITarsVisionEngine(BaseModel):
    """官方视觉编码器。kwargs: pixel_values、image_grid_thw；返回CPU图像特征张量。"""
    ENV = 'hf4-media'
    HEAVY_INFERENCE = True
    VRAM_GB = 3.0

    def _load_impl(self, device_id=None):
        import torch
        from accelerate import init_empty_weights
        from safetensors import safe_open
        from transformers import AutoConfig
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VisionTransformerPretrainedModel
        from .stage_common import snapshot_path, inference_dtype, memory_budget
        snapshot = snapshot_path()
        config = AutoConfig.from_pretrained(snapshot, local_files_only=True)
        dtype = inference_dtype(torch)
        with init_empty_weights():
            self.model = Qwen2_5_VisionTransformerPretrainedModel._from_config(
                config.vision_config, attn_implementation='sdpa')
        size = sum(p.numel() * torch.tensor([], dtype=dtype).element_size() for p in self.model.parameters())
        index = json.loads((snapshot / 'model.safetensors.index.json').read_text())['weight_map']
        keys = {k: v for k, v in index.items() if k.startswith(('visual.', 'model.visual.'))}
        if not keys:
            raise RuntimeError('UI-TARS checkpoint缺少视觉权重')
        device = torch.device(device_id or self.device)
        if memory_budget(torch)[device.index] < size:
            raise RuntimeError('UI-TARS视觉阶段实时显存不足')
        weights = {}
        for shard in sorted(set(keys.values())):
            with safe_open(str(snapshot / shard), framework='pt', device='cpu') as handle:
                for key, filename in keys.items():
                    if filename == shard:
                        name = key.removeprefix('model.').removeprefix('visual.')
                        weights[name] = handle.get_tensor(key).to(dtype=dtype)
        self.model.load_state_dict(weights, strict=True, assign=True)
        weights.clear()
        self.model = self.model.eval().to(device)
        self._model_source = 'UI-TARS-1.5 official visual encoder'
        self._model_cache_path = str(snapshot)

    def _infer_impl(self, pixel_values, image_grid_thw):
        import torch
        with torch.inference_mode():
            return self.model(pixel_values.to(device=self.device, dtype=self.model.dtype),
                              grid_thw=image_grid_thw.to(self.device)).cpu()
