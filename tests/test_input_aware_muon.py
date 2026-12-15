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


def test_host_budgets_fit_complete_buffers():
    # 8B query and key widths, without allocating model storage.
    with torch.device("meta"):
        model = nn.Sequential(nn.Linear(4096, 4096), nn.Linear(4096, 1024)).bfloat16()
    kwargs = dict(lr=1e-5, weight_decay=0, gpu_gram_budget_mb=65, gpu_master_budget_mb=32)
    opt = InputAwareMuon(model, set(), cpu_state=True, **kwargs)
    assert opt._device_grams == {model[0].weight}
    assert opt._device_masters == {model[1].weight}
    with pytest.raises(ValueError, match="cpu_state"):
        InputAwareMuon(model, set(), **kwargs)
    with pytest.raises(ValueError, match="nonnegative"):
        InputAwareMuon(model, set(), cpu_state=True, **{**kwargs, "gpu_gram_budget_mb": -1})


@pytest.mark.parametrize("fault", ["copy", "mutation", "repeat", "missing"])
def test_share_metrics_requires_identical_inputs(fault):
    model = nn.Module()
    model.gate_proj = nn.Linear(3, 4)
    model.up_proj = nn.Linear(3, 4)
    opt = InputAwareMuon(model, set(), lr=0.01, weight_decay=0, cpu_state=True, share_metrics=True)
    x = torch.ones(2, 3)
    with (pytest.raises(ValueError, match="mismatch|repeated|missing"),
          torch.no_grad(), opt.observe(torch.ones(2, dtype=torch.bool))):
        model.gate_proj(x)
        if fault == "mutation":
            x.add_(1)
        if fault == "repeat":
            model.gate_proj(x)
        if fault != "missing":
            model.up_proj(x.clone() if fault == "copy" else x)
    assert not opt._observed and opt._indices is None


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_shared_qwen_metrics_and_host_budgets_match_full_state(tmp_path, device):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(1)
    cfg = Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                      num_attention_heads=2, num_key_value_heads=1, head_dim=8, use_cache=False,
                      attn_implementation="eager")
    reference = Qwen3ForCausalLM(cfg).bfloat16().to(device)
    reference.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    candidate = copy.deepcopy(reference)
    opts = dict(lr=1e-5, weight_decay=0, refresh=2, cpu_state=True)
    base = InputAwareMuon(reference, set(), **opts)
    fast = InputAwareMuon(candidate, set(), **opts, share_metrics=True, gpu_gram_budget_mb=1,
                          gpu_master_budget_mb=1)
    ids = torch.randint(1, 32, (2, 2, 7), device=device)
    masks = (torch.rand(2, 7, 2, device=device) > 0.2).transpose(-1, -2)
    masks[:, :, 0] = True

    def update(model, opt, refreshing):
        opt.zero_grad()
        for tokens, mask in zip(ids, masks, strict=True):
            with opt.observe(mask):
                logits = model(tokens, attention_mask=mask).logits
            assert not opt._observed and opt._indices is None
            logits[mask].float().square().mean().backward()
        assert len(opt._moments) == ((4 if opt._sources else 7) if refreshing else 0)
        opt.step()

    # Resume an existing unshared checkpoint, cross a refresh and reuse the new factors.
    update(reference, base, True)
    candidate.load_state_dict(reference.state_dict())
    saved = copy.deepcopy(base.state_dict())
    fast.load_state_dict(saved)
    gate = candidate.model.layers[0].mlp.gate_proj.weight
    up = candidate.model.layers[0].mlp.up_proj.weight
    assert fast.state[gate]["factor"] is fast.state[up]["factor"]
    # Even a one-bit discrepancy in a legacy factor must prevent its reuse.
    altered = copy.deepcopy(base.state_dict())
    idx = next(i for g, sg in zip(fast.param_groups, altered["param_groups"], strict=True)
               for p, i in zip(g["params"], sg["params"], strict=True) if p is up)
    altered["state"][idx]["factor"].view(torch.int32)[0, 0].bitwise_xor_(1)
    fast.load_state_dict(altered)
    assert fast.state[gate]["factor"] is not fast.state[up]["factor"]
    fast.load_state_dict(saved)
    for refresh in (False, True, False):
        update(reference, base, refresh)
        update(candidate, fast, refresh)
        torch.testing.assert_close(reference.state_dict(), candidate.state_dict(), atol=0, rtol=0)
        torch.testing.assert_close(base.state_dict(), fast.state_dict(), check_device=False, atol=0, rtol=0)
    for p, owner in fast._sources.items():
        assert fast.state[p]["factor"] is fast.state[owner]["factor"]
        assert fast.state[p]["factor"].device.type == "cpu"
        assert fast.state[p]["master"].device.type == device

    # A checkpoint from the shared path must be safe for the original resident path,
    # which overwrites individual factor buffers in-place during the next refresh.
    path = tmp_path / "optimizer.pt"
    torch.save(fast.state_dict(), path)
    fresh = Qwen3ForCausalLM(cfg).bfloat16().to(device)
    restored = InputAwareMuon(fresh, set(), lr=1e-5, weight_decay=0)
    restored.load_state_dict(torch.load(path, map_location="cpu", mmap=True, weights_only=True))
    assert len({s["factor"].data_ptr() for s in restored.state.values() if "factor" in s}) == 7

    # Restart the shared run from disk with masters offloaded. The auxiliary
    # AdamW moments must continue from step 4, not reset in the new optimizer.
    fresh = Qwen3ForCausalLM(cfg).bfloat16().to(device)
    fresh.load_state_dict(candidate.state_dict())
    fresh.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    resumed = InputAwareMuon(fresh, set(), **opts, share_metrics=True)
    resumed.load_state_dict(torch.load(path, map_location="cpu", mmap=True, weights_only=True))
    for p, owner in resumed._sources.items():
        assert resumed.state[p]["factor"] is resumed.state[owner]["factor"]
        assert resumed.state[p]["master"].device.type == "cpu"
    update(reference, base, True)
    update(fresh, resumed, True)
    assert resumed.adam.state[fresh.lm_head.weight]["step"].item() == 5
    torch.testing.assert_close(reference.state_dict(), fresh.state_dict(), atol=0, rtol=0)
    torch.testing.assert_close(base.state_dict(), resumed.state_dict(), check_device=False, atol=0, rtol=0)


@pytest.mark.parametrize("host", [True, False])
def test_gradient_momentum_before_whitening_and_hidden_only_scale(host):
    torch.manual_seed(97)
    layer = nn.Linear(6, 4)
    opt = InputAwareMuon(layer, set(), lr=1e-3, weight_decay=0, refresh=1,
                         cpu_state=host, hidden_lr_scale=8, momentum=0.9)
    reference = copy.deepcopy(layer)
    aux = torch.optim.AdamW([reference.bias], lr=1e-3, weight_decay=0)
    velocity = torch.zeros_like(layer.weight)
    mask = torch.ones(3, 4, dtype=torch.bool)
    for _ in range(3):
        x = torch.randn(3, 4, 6)
        opt.zero_grad()
        with opt.observe(mask):
            layer(x).square().sum().backward()
        reference.bias.grad = layer.bias.grad.clone()
        gradient = layer.weight.grad.clone()
        velocity = velocity * 0.9 + gradient
        factor = metric_factor(x[mask].T @ x[mask] / mask.sum(), 1e-3)
        expected = layer.weight.detach().clone().add_(dualize(velocity, factor), alpha=-8e-3)
        opt.step()
        aux.step()
        torch.testing.assert_close(layer.weight.grad, gradient, rtol=0, atol=0)
        torch.testing.assert_close(layer.weight, expected)
        torch.testing.assert_close(layer.bias, reference.bias, rtol=0, atol=0)
        torch.testing.assert_close(opt.state[layer.weight]["momentum_buffer"], velocity)


def test_hidden_options_round_trip_and_default_has_no_buffer():
    torch.manual_seed(3)
    layer = nn.Linear(7, 3).bfloat16()
    kwargs = dict(lr=1e-5, weight_decay=0, refresh=2, cpu_state=True)
    control = copy.deepcopy(layer)
    ref = InputAwareMuon(control, set(), **kwargs)
    opt = InputAwareMuon(layer, set(), **kwargs, momentum=0.9)
    x = torch.randn(4, 6, 7).bfloat16()
    mask = torch.ones(4, 6, dtype=torch.bool)
    make_step(layer, opt, x, mask)
    make_step(control, ref, x, mask)
    assert "momentum_buffer" not in ref.state[control.weight]
    torch.testing.assert_close(opt.state[layer.weight]["master"], ref.state[control.weight]["master"], rtol=0, atol=0)
    other = nn.Linear(7, 3).bfloat16()
    other.load_state_dict(layer.state_dict())
    resumed = InputAwareMuon(other, set(), **kwargs, momentum=0.9)
    resumed.load_state_dict(copy.deepcopy(opt.state_dict()))
    for _ in range(3):
        x = torch.randn_like(x)
        make_step(layer, opt, x, mask)
        make_step(other, resumed, x, mask)
    assert resumed.state[other.weight]["momentum_buffer"].dtype == torch.float32
    torch.testing.assert_close(opt.state[layer.weight], resumed.state[other.weight], rtol=0, atol=0)
    for invalid in [dict(momentum=1), dict(momentum=-0.5), dict(hidden_lr_scale=0), dict(hidden_lr_scale=float("nan"))]:
        with pytest.raises(ValueError):
            InputAwareMuon(layer, set(), **kwargs, **invalid)


@pytest.mark.parametrize("chunk", [2, 3, 8])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="GPU required"))])
def test_staged_refresh_matches_host_across_partial_chunks(chunk, device):
    torch.manual_seed(42)
    base = nn.Linear(7, 4, bias=False, device=device, dtype=torch.bfloat16)
    staged = copy.deepcopy(base)
    opts = dict(lr=0.005, weight_decay=0, refresh=2, cpu_state=True)
    eager = InputAwareMuon(base, set(), **opts)
    fast = InputAwareMuon(staged, set(), **opts, gram_chunk=chunk)
    for i in range(3):
        for length in (3, 4, 2, 5, 6, 7):
            x = torch.randn(2, length, 7, dtype=torch.bfloat16, device=device)
            mask = torch.rand(2, length, device=device) > 0.25
            for model, opt in ((base, eager), (staged, fast)):
                with opt.observe(mask):
                    loss = model(x)[mask].float().sum()
                loss.backward()
        if i % 2:
            assert not fast._moments
        for opt in (eager, fast):
            opt.step()
            opt.zero_grad()
            assert not opt._moments
        torch.testing.assert_close(eager.state_dict(), fast.state_dict(), atol=0, rtol=0)
        torch.testing.assert_close(base.weight, staged.weight, atol=0, rtol=0)
    for bad in (0, -1, 1.5):
        with pytest.raises(ValueError):
            InputAwareMuon(base, set(), **opts, gram_chunk=bad)
