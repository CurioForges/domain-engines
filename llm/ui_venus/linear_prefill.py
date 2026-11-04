"""Bound temporary tensors while preserving Qwen3.5's native delta-rule scan."""
import torch
from transformers.models.qwen3_5 import modeling_qwen3_5

native_delta_rule = modeling_qwen3_5.torch_chunk_gated_delta_rule


def streaming_delta_rule(query, key, value, g, beta, chunk_size=64,
                         initial_state=None, output_final_state=False,
                         use_qk_l2norm_in_kernel=False, **kwargs):
    # Native chunks and their recurrence stay unchanged. Only eight chunks'
    # temporary fp32 tensors coexist, rather than the entire prompt's tensors.
    block_length = chunk_size * 8
    output = value.new_empty(value.shape, dtype=query.dtype)
    state = initial_state
    for start in range(0, query.shape[1], block_length):
        end = start + block_length
        part, state = native_delta_rule(query[:, start:end], key[:, start:end],
            value[:, start:end], g[:, start:end], beta[:, start:end],
            chunk_size=chunk_size, initial_state=state, output_final_state=True,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, **kwargs)
        output[:, start:end] = part
    return output, state if output_final_state else None


def register():
    # Worker-local backend selection. No installed package or checkpoint changes.
    modeling_qwen3_5.torch_chunk_gated_delta_rule = streaming_delta_rule
