import torch

from experiments.iam_extension.fixed_gram import compare, pair


def test_same_gradient_through_staged_and_eager_refresh():
    torch.manual_seed(21)
    layer = torch.nn.Linear(48, 24, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        layer.weight.zero_()
    arms = pair(layer)
    for i in range(32):
        mask = torch.arange(13) < 7 + i % 5
        rows = torch.randn(13, 48, dtype=torch.bfloat16)
        for shadow, opt in arms:
            with torch.no_grad(), opt.observe(mask):
                shadow(rows)
    layer.weight.grad = torch.randn_like(layer.weight)
    out = compare(layer, arms)
    assert out["tokens"] == sum(7 + i % 5 for i in range(32))
    assert out["exact"] and out["changed"] > 0
