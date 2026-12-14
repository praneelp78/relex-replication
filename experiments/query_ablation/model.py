"""Loaded only by vLLM workers evaluating a ReplayQwen3ForCausalLM config."""
from pathlib import Path

import torch
from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM

from experiments.query_ablation import replace_query
from relex_replication.data import sha256_file


class ReplayQwen3ForCausalLM(Qwen3ForCausalLM):
    def load_weights(self, weights):
        loaded = super().load_weights(weights)
        attn = self.model.layers[0].self_attn
        layer = attn.qkv_proj
        rank = get_tensor_model_parallel_rank()
        size = get_tensor_model_parallel_world_size()
        query = layer.weight[:attn.q_size].detach().float().clone()
        spec = self.config.query_ablation
        path = Path(spec['component'])
        if (layer.bias is not None or layer.weight.dtype != torch.bfloat16 or
                sha256_file(path) != spec['sha256'] or spec['fraction'] not in (0, 25, 50)):
            raise ValueError('Invalid ablation config or unsupported QKV projection')
        delta = torch.load(path, weights_only=True, map_location='cpu')
        if delta.shape != (attn.q_size * size, query.size(1)) or not torch.isfinite(delta).all():
            raise ValueError('Invalid query component')
        piece = delta.chunk(size)[rank].to(query.device)
        if spec['fraction']:
            query.sub_(piece)
        layer.register_buffer('replayed_query', query, persistent=False)
        layer.register_forward_hook(replace_query)
        print(f"Query replay TP rank {rank}, bottom {spec['fraction']}%, "
              f"query norm {query.norm().item():.8g}, component norm {piece.norm().item():.8g}", flush=True)
        return loaded
