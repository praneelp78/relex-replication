import copy
from math import sqrt

import pytest
import torch
from torch import nn

from relex_replication.input_aware_muon import InputAwareMuon, dualize, metric_factor


def test_metric_recovers_small_negative_roundoff_and_rejects_nonfinite():
    # Just over one ULP off a rank-one Gram. The requested ridge alone is too small in FP32.
    moment = torch.tensor([[1.0, 1.00000012], [1.00000012, 1.0]])
    factor = metric_factor(moment, 1e-8).double()
    recovered = factor @ factor.T
    assert torch.linalg.eigvalsh(recovered).min() > 0
    torch.testing.assert_close(recovered, moment.double(), atol=5e-7, rtol=0)
    with pytest.raises(FloatingPointError, match="nonfinite input second moment"):
        metric_factor(torch.full((2, 2), torch.inf), 1e-3)


def exact(grad, cov, damping):
    values, vectors = torch.linalg.eigh(cov.double())
    ridge = damping * values.mean().clamp_min(1e-6)
    inv = (vectors * (values + ridge).rsqrt()) @ vectors.T
    white = grad.double() @ inv
    u, s, vh = torch.linalg.svd(white, full_matrices=False)
    q = (u * (s > s.max() * 1e-10)) @ vh
    return sqrt(grad.shape[0] / grad.shape[1]) * q @ inv


@pytest.mark.parametrize("shape", [(4, 9), (9, 4), (4, 4)])
def test_geometry(shape):
    rng = torch.Generator().manual_seed(1)
    g = torch.randn(shape, generator=rng)
    x = torch.randn(23, shape[1], generator=rng)
    x[:, 0] = x[:, 1] + 0.01 * x[:, 0]
    for cov in (x.T @ x / len(x), torch.eye(shape[1])):
        factor = metric_factor(cov, 1e-3)
        d = dualize(g, factor)
        torch.testing.assert_close(d.double(), exact(g, cov, 1e-3), atol=6e-4, rtol=6e-4)
        assert torch.linalg.matrix_norm(d @ factor, 2) <= sqrt(shape[0] / shape[1]) * 1.0001
        assert (d * g).sum() > 0
        assert torch.count_nonzero(dualize(torch.zeros_like(g), factor)) == 0


def make_step(net, opt, x, mask):
    opt.zero_grad()
    with opt.observe(mask):
        out = net(x)
        out[mask].float().square().mean().backward()
    opt.step()


@pytest.mark.parametrize("cpu_state", [False, True])
def test_mask_accumulation_and_bfloat_resume(cpu_state):
    torch.manual_seed(4)
    net = nn.Linear(7, 3).bfloat16()
    other = copy.deepcopy(net)
    def optimizer(m):
        return InputAwareMuon(m, {"weight"}, lr=3e-4, weight_decay=0.002, refresh=3, cpu_state=cpu_state)

    opt = optimizer(net)
    x = torch.randn(2, 5, 7).bfloat16()
    mask = torch.rand(2, 5) > 0.3
    # Unequal microbatches and large padding values must yield a token-weighted metric.
    x[~mask] = 900
    for xx, mm in zip(x.split(1), mask.split(1), strict=True):
        with opt.observe(mm):
            net(xx)[mm].float().sum().backward()
    opt.step()
    valid = x[mask].float()
    torch.testing.assert_close(opt.state[net.weight]["factor"], metric_factor(valid.T @ valid / len(valid), 1e-3))
    other.load_state_dict(net.state_dict())
    resumed = optimizer(other)
    resumed.load_state_dict(copy.deepcopy(opt.state_dict()))
    for _ in range(3):
        make_step(net, opt, x, mask)
        make_step(other, resumed, x, mask)
    assert resumed.state[other.weight]["master"].dtype == torch.float32
    torch.testing.assert_close(net.weight, other.weight, atol=0, rtol=0)
    torch.testing.assert_close(net.bias, other.bias, atol=0, rtol=0)


def test_nonfinite_step_leaves_parameters_untouched():
    layer = nn.Linear(2, 1)
    opt = InputAwareMuon(layer, {"weight"}, lr=0.01, weight_decay=0.0)
    opt.zero_grad()
    x = torch.ones(3, 2)
    with opt.observe(torch.ones(3, dtype=torch.bool)):
        layer(x).sum().backward()
    layer.bias.grad.fill_(float("nan"))
    original = layer.weight.clone()
    with pytest.raises(FloatingPointError):
        opt.step()
    torch.testing.assert_close(layer.weight, original, rtol=0, atol=0)


def test_equal_output_change_under_input_rescaling():
    # With an invertible coordinate change, an undamped metric gives the same
    # physical output perturbation. A negligible ridge approximates that limit.
    torch.manual_seed(18)
    x = torch.randn(40, 6, dtype=torch.float64)
    grad = torch.randn(3, 6, dtype=x.dtype)
    rotation, _ = torch.linalg.qr(torch.randn(6, 6, dtype=x.dtype))
    transform = rotation @ torch.diag(torch.linspace(0.25, 3, 6, dtype=x.dtype))
    transformed = x @ transform
    d = dualize(grad, metric_factor(x.T @ x / len(x), 1e-10))
    d_new = dualize(grad @ transform, metric_factor(transformed.T @ transformed / len(x), 1e-10))
    torch.testing.assert_close(transformed @ d_new.T, x @ d.T, rtol=1e-7, atol=1e-7)
