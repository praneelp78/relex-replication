from tempfile import TemporaryDirectory

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from experiments.iam_extension.fixed_gram import compare, pair
from relex_replication.input_aware_muon import metric_factor


def fixed_example(rank):
    torch.manual_seed(7)
    layer = nn.Linear(4, 3, bias=False, dtype=torch.bfloat16)
    arms = pair(layer, lr=0.01)
    # Distinct masks and token counts on the two ranks. Integer rows keep the reference sum exact.
    rows = torch.arange(4 * 16 * 4).view(16, 4, 4).remainder(7).to(torch.bfloat16)
    mask = torch.tensor([True, True, False, bool(rank)])
    for x in rows:
        for shadow, opt in arms:
            with opt.observe(mask):
                shadow(x)
    layer.weight.grad = torch.full_like(layer.weight, 1 + rank)
    return layer, arms, rows


def test_fixed_gram_comparison_checks_local_sums():
    layer, arms, _ = fixed_example(0)
    staged, opt = arms[1]
    opt._moments[staged.weight].total[0, 0] += 1
    with pytest.raises(AssertionError):
        compare(layer, arms)
    layer, arms, _ = fixed_example(0)
    assert compare(layer, arms)["tokens"] == 32


def pooled_example(rank, url):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=url, world_size=2, rank=rank)
    try:
        layer, arms, rows = fixed_example(rank)
        output = compare(layer, arms)
        assert output["rank_tokens"] == [32, 48] and output["tokens"] == 80
        assert len(set(output["local_grams"])) == 2
        pooled = rows[:, [0, 1, 0, 1, 3]].float().reshape(-1, 4)
        expected = metric_factor(pooled.T @ pooled / len(pooled), 1e-3)
        for shadow, opt in arms:
            assert (shadow.weight.grad == 1.5).all()
            torch.testing.assert_close(opt.state[shadow.weight]["factor"], expected, atol=0, rtol=0)
    finally:
        dist.destroy_process_group()


def test_staged_and_eager_agree_across_ranks():
    with TemporaryDirectory() as tmp:
        mp.spawn(pooled_example, args=(f"file://{tmp}/init",), nprocs=2, join=True)
