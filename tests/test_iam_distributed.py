from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from relex_replication.input_aware_muon import InputAwareMuon, metric_factor


def _worker(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, world_size=2, rank=rank)
    try:
        torch.manual_seed(1)
        layer = nn.Linear(3, 2, bias=False)
        opt = InputAwareMuon(layer, {"weight"}, lr=0.01, weight_decay=0)
        x = torch.arange(18, dtype=torch.float).reshape(2, 3, 3)
        mask = torch.tensor([[True, False, False], [True, True, True]])
        with opt.observe(mask[rank]):
            layer(x[rank])[mask[rank]].sum().backward()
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


def test_global_token_weighting():
    with TemporaryDirectory() as tmp:
        mp.spawn(_worker, args=(f"file://{tmp}/rendezvous",), nprocs=2, join=True)
