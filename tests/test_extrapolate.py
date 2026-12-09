import numpy as np
import pytest
import torch
from conftest import write_model
from safetensors.torch import load_file, save_file

from relex_replication import extrapolate as ex


@pytest.mark.parametrize("override", [None, {"a.weight": 7300.0}])
def test_first_update_scaling_is_exact(run, tmp_path, override):
    ex.build(run, tmp_path / "out", alpha=1000.0, tensor_alphas=override)
    base = load_file(run / "base_model/model.safetensors")
    step1 = load_file(run / "trajectory/global_step_1/model.safetensors")
    out = load_file(tmp_path / "out/model.safetensors")
    for name, w0 in base.items():
        scale = (override or {}).get(name, 1000.0)
        expected = (w0.float() + scale * (step1[name].float() - w0.float())).to(torch.bfloat16)
        assert out[name].dtype == torch.bfloat16
        assert torch.equal(out[name], expected)
    assert (tmp_path / "out/config.json").exists()


def test_relex_matches_reference_formula(run, tmp_path):
    ex.build(run, tmp_path / "out", prefix=3, target_step=500)
    base = ex.TensorStore(run / "base_model")
    snapshots = [ex.TensorStore(run / "trajectory" / f"global_step_{s}") for s in (1, 2, 3)]
    out = load_file(tmp_path / "out/model.safetensors")
    for name in base.names:
        w0 = base.read_block(name, 0, base.shape(name)[0])
        history = np.stack([
            (s.read_block(name, 0, base.shape(name)[0]).half() - w0.half()).reshape(-1).float().numpy()
            for s in snapshots
        ])
        u, sigma, vt = np.linalg.svd(history.astype(np.float64), full_matrices=False)
        coefficients = u[:, 0] * sigma[0]
        slope, intercept = np.polyfit(np.arange(3), coefficients, 1)
        reference = w0.float().reshape(-1) + torch.from_numpy(vt[0] * (slope * 499 + intercept)).float()
        torch.testing.assert_close(out[name].float().reshape(-1), reference, atol=1e-2, rtol=1e-2)


def test_exact_rank1_line_extrapolates_linearly():
    history = np.outer(np.arange(1, 6, dtype=np.float32), np.array([0.5, -2.0, 1.0], dtype=np.float32))
    left, top = ex.rank1_from_gram(history @ history.T)
    direction = history.T @ left / np.float32(top)
    direction, coefficients = ex.canonicalize_sign(direction, history @ direction)
    assert direction[np.argmax(np.abs(direction))] > 0
    np.testing.assert_allclose(np.outer(coefficients, direction), history, atol=1e-5)
    predicted = ex.predict_coefficient(coefficients, 500) * direction
    np.testing.assert_allclose(predicted, 500 * history[0], rtol=1e-4)


def test_blocking_matches_single_pass(tmp_path):
    torch.manual_seed(1)
    shape = (5, 300_000)  # three rows per 1M-element block -> two blocks
    base = torch.randn(shape).bfloat16()
    write_model(tmp_path / "base_model", {"w": base})
    for step in (1, 2):
        noise = torch.randn(shape) * 1e-3
        weights = {"w": (base.float() + step * 1e-2 + noise).bfloat16()}
        write_model(tmp_path / "trajectory" / f"global_step_{step}", weights)
    assert len(list(ex.blocks(shape))) == 2
    stores = [ex.TensorStore(tmp_path / "trajectory" / f"global_step_{s}") for s in (1, 2)]
    direction, coefficients = ex.stream_rank1(ex.TensorStore(tmp_path / "base_model"), stores, "w")
    history = ex.history_block(ex.TensorStore(tmp_path / "base_model"), stores, "w", 0, shape[0])
    left, top = ex.rank1_from_gram(history @ history.T)
    expected = history.T @ left / np.float32(top)
    expected, expected_coefficients = ex.canonicalize_sign(expected, history @ expected)
    np.testing.assert_allclose(direction, expected, rtol=1e-4, atol=1e-7)
    np.testing.assert_allclose(coefficients, expected_coefficients, rtol=1e-4)


def test_shared_prefix_factors_match_independent_checkpoints_and_invalidate_on_change(run, tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    cache = tmp_path / 'cache'
    direct = ex.stream_rank1
    calls = []

    def counted(*args):
        calls.append(args[-1])
        return direct(*args)

    def build(scale, horizon, path, factors=None):
        ex.build(run, path, prefix=3, target_step=horizon, lam=scale, factor_cache=factors)
        return load_file(path / 'model.safetensors')

    settings = [(0.3, 500), (1.5, 250)]
    expected = [build(s, h, tmp_path / f'direct-{s}') for s, h in settings]
    monkeypatch.setattr(ex, 'stream_rank1', counted)
    with ThreadPoolExecutor(max_workers=2) as pool:
        cached = list(pool.map(lambda v: build(*v, tmp_path / f'cached-{v[0]}', cache), settings))
    assert sorted(calls) == sorted(expected[0])
    for actual, ref in zip(cached, expected, strict=True):
        assert actual.keys() == ref.keys()
        assert all(torch.equal(actual[k], ref[k]) for k in ref)

    step = run / 'trajectory/global_step_2'
    weights = load_file(step / 'model.safetensors')
    replacement = step / 'replacement.safetensors'
    save_file({name: value + 1 for name, value in weights.items()}, replacement)
    replacement.replace(step / 'model.safetensors')
    calls.clear()
    changed = build(0.3, 500, tmp_path / 'changed', cache)
    assert sorted(calls) == sorted(expected[0])
    reference = build(0.3, 500, tmp_path / 'changed-direct')
    assert all(torch.equal(changed[k], reference[k]) for k in reference)
