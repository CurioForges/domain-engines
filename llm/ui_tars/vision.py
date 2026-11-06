"""UI-TARS visual encoding, with its own BaseModel worker lifecycle."""
import logging
import json
from domains.engines.base import BaseModel
logger = logging.getLogger(__name__)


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
        sizes = image_grid_thw.prod(dim=-1).tolist()
        logger.info('逐图视觉编码：保留全部 %s 张截图及原始顺序', len(sizes), extra={'layer': 'ENGINES', 'component': type(self).__name__})
        features = []
        with torch.inference_mode():
            for pixels, grid in zip(pixel_values.split(sizes), image_grid_thw.split(1)):
                features.append(self.model(pixels.to(device=self.device, dtype=self.model.dtype),
                                           grid_thw=grid.to(self.device)).cpu())
        return torch.cat(features, dim=0)
