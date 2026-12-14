"""Optional vLLM plugin for a paired first-query intervention on saved Qwen3 models."""

import torch
from torch.nn.functional import linear


def register():
    from vllm import ModelRegistry

    ModelRegistry.register_model('ReplayQwen3ForCausalLM', 'experiments.query_ablation.model:ReplayQwen3ForCausalLM')


def replace_query(module, inputs, output):
    # Fused QKV is split into [Q | K | V] locally on each tensor-parallel rank.
    # Compute Q in FP32 in both arms. Round the result only after the correction.
    qkv, bias = output
    query = linear(inputs[0].float(), module.replayed_query)
    return torch.cat((query.to(qkv.dtype), qkv[..., query.size(-1):]), dim=-1), bias
