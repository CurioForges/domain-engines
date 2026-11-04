"""Use native SDPA's efficient kernel with the same grouped-query attention values."""


def register_attention():
    import torch
    from transformers import AttentionInterface
    from transformers.integrations.sdpa_attention import (
        repeat_kv, sdpa_attention_forward, use_gqa_in_sdpa,
    )
    from transformers.masking_utils import AttentionMaskInterface, ALL_MASK_ATTENTION_FUNCTIONS

    if torch.backends.cuda.is_flash_attention_available():
        return 'sdpa'

    def fara_sdpa(module, query, key, value, attention_mask, **kwargs):
        groups = getattr(module, 'num_key_value_groups', 1)
        if groups > 1 and use_gqa_in_sdpa(attention_mask, key, value):
            # Preserve the compact decoder KV cache. Only present equivalent
            # repeated heads to SDPA, whose efficient Windows kernel requires
            # equal query/key/value head counts. The original forward still
            # owns masking, scaling, causal/decode rules and the attention op.
            key = repeat_kv(key, groups)
            value = repeat_kv(value, groups)
        return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)

    AttentionInterface.register('fara_sdpa', fara_sdpa)
    AttentionMaskInterface.register('fara_sdpa', ALL_MASK_ATTENTION_FUNCTIONS['sdpa'])
    return 'fara_sdpa'
