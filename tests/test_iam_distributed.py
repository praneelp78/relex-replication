from tempfile import TemporaryDirectory

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from relex_replication.input_aware_muon import InputAwareMuon, metric_factor


def _worker(rank, rendezvous, backend):
    device = torch.device("cpu")
    if backend == "nccl":
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
    dist.init_process_group(backend, init_method=rendezvous, world_size=2, rank=rank)
    try:
        torch.manual_seed(1)
        layer = nn.Linear(3, 2, bias=False).to(device)
        opt = InputAwareMuon(layer, {"weight"}, lr=0.01, weight_decay=0, refresh=1)
        x = torch.arange(18, device=device, dtype=torch.float).reshape(2, 3, 3)
        mask = torch.tensor([[True, False, False], [True, True, True]], device=device)
        for _ in range(2):
            opt.zero_grad()
            with opt.observe(mask[rank]):
                layer(x[rank])[mask[rank]].sum().backward()
            assert opt._moments[layer.weight][0].is_contiguous()
            dist.all_reduce(layer.weight.grad)
            layer.weight.grad.div_(2)
            opt.step()
        expected = metric_factor(x[mask].T @ x[mask] / mask.sum(), 1e-3)
        torch.testing.assert_close(opt.state[layer.weight]["factor"], expected)
        other = layer.weight.detach().clone()
        dist.broadcast(other, src=0)
        torch.testing.assert_close(layer.weight, other, rtol=0, atol=0)

        # The same rank-local masks apply to both projections. One reduction per
        # distinct input must yield the pooled token-weighted factor on each rank.
        pair = nn.Module()
        pair.gate_proj = nn.Linear(3, 2, bias=False).to(device)
        pair.up_proj = nn.Linear(3, 2, bias=False).to(device)
        shared = InputAwareMuon(pair, set(), lr=0.01, weight_decay=0, cpu_state=True,
                                share_metrics=True, gpu_gram_budget_mb=1)
        local = x[rank]
        with shared.observe(mask[rank]):
            loss = (pair.gate_proj(local) + pair.up_proj(local))[mask[rank]].sum()
        loss.backward()
        assert len(shared._moments) == 1
        assert shared._moments[pair.gate_proj.weight][0].device == device
        for p in pair.parameters():
            dist.all_reduce(p.grad)
            p.grad.div_(2)
        shared.step()
        for p in pair.parameters():
            torch.testing.assert_close(shared.state[p]["factor"], expected.cpu())
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("backend", ["gloo", pytest.param("nccl", marks=pytest.mark.skipif(
    torch.cuda.device_count() < 2, reason="requires two CUDA GPUs"))])
def test_global_token_weighting(backend):
    with TemporaryDirectory() as tmp:
        mp.spawn(_worker, args=(f"file://{tmp}/rendezvous", backend), nprocs=2, join=True)
