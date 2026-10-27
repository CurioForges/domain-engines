"""Shared checkpoint and memory configuration for the UI-TARS child engines."""
from pathlib import Path
from domains.engines.base import models_dir


def snapshot_path():
    from huggingface_hub import snapshot_download
    from .engine import MODEL_ID, MODEL_REVISION
    return Path(snapshot_download(repo_id=MODEL_ID, revision=MODEL_REVISION,
                                 cache_dir=str(models_dir() / 'hf_cache'), local_files_only=True))


def memory_budget(torch):
    return {i: max(0, torch.cuda.mem_get_info(i)[0] - int(1.5 * 1024**3))
            for i in range(torch.cuda.device_count())}


def inference_dtype(torch):
    return torch.bfloat16 if all(torch.cuda.get_device_capability(i)[0] >= 8
                                for i in range(torch.cuda.device_count())) else torch.float16


def generation_budget(context_limit, input_tokens, kv_bytes_per_token, free_bytes,
                      reserve_bytes=int(1.5 * 1024**3)):
    """Bound output by the checkpoint context and actual per-device KV capacity."""
    remaining = context_limit - input_tokens
    if remaining < 1:
        raise ValueError(f'UI-TARS输入已占满模型上下文：input={input_tokens}, context={context_limit}')
    if not kv_bytes_per_token or any(n <= 0 for n in kv_bytes_per_token.values()):
        raise RuntimeError('无法确定UI-TARS语言模型的KV缓存预算')
    limits = [(max(0, free_bytes.get(device, 0) - reserve_bytes) // size) - input_tokens
              for device, size in kv_bytes_per_token.items()]
    budget = min(remaining, *limits)
    if budget < 1:
        raise RuntimeError('UI-TARS当前显存不足以容纳输入KV缓存和完整生成空间')
    return int(budget)
