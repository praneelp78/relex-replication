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
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("backend", ["gloo", pytest.param("nccl", marks=pytest.mark.skipif(
    torch.cuda.device_count() < 2, reason="requires two CUDA GPUs"))])
def test_global_token_weighting(backend):
    with TemporaryDirectory() as tmp:
        mp.spawn(_worker, args=(f"file://{tmp}/rendezvous", backend), nprocs=2, join=True)
