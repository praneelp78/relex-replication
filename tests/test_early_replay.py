import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from experiments.query_ablation import replace_query
from experiments.query_ablation.fixed_inputs import normalized_inputs, responses
from experiments.query_ablation.text_mix import compare
from experiments.remove_early_component import QUERY, extract, fidelity
from experiments.replay_early_updates import eigenbasis, mean_and_ridge, replay
from experiments.replay_network import low_filter, measure
from relex_replication.input_aware_muon import metric_factor


def test_fixed_query_inputs_match_first_block(tmp_path):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    config = Qwen3Config(vocab_size=13, hidden_size=8, num_hidden_layers=1, intermediate_size=16,
                         num_attention_heads=2, num_key_value_heads=1, head_dim=4, rms_norm_eps=1e-5)
    model = Qwen3ForCausalLM(config).bfloat16().eval()
    captured = []
    model.model.layers[0].self_attn.q_proj.register_forward_pre_hook(
        lambda _, args: captured.append(args[0].detach()))
    ids = torch.tensor([8, 1, 8, 2])
    with torch.inference_mode():
        model(ids[None, :])
    save_file({key: value for key, value in model.state_dict().items()
               if key in ('model.embed_tokens.weight', 'model.layers.0.input_layernorm.weight')},
              tmp_path / 'model.safetensors')
    actual = normalized_inputs(tmp_path, ids, config.rms_norm_eps)
    torch.testing.assert_close(actual, captured[0][0].double(), atol=0, rtol=0)


def test_fixed_query_replay_matches_repeated_tokens_and_unregularized_moment():
    x = torch.tensor([[1., 3., 2.], [-1., .5, 3.], [4., 0., 1.]], dtype=torch.float64)
    left = torch.tensor([[1., 0., 1.], [2., 3., 0.]], dtype=torch.float64)
    right = left.flip(1) * -2
    raw = x[[0, 2, 2, 2]]
    ridge = .4
    factor = torch.linalg.cholesky(raw.T @ raw / len(raw) + ridge * torch.eye(3, dtype=x.dtype))
    counts = {'test': torch.tensor([1, 0, 3])}
    rows = list(responses(left, right, {32: x}, counts, factor, ridge))
    assert [row[:3] for row in rows] == [(32, 'test', 4), (497, 'training', '')]
    a, b = raw @ left.T, raw @ right.T
    expected = (a.square().sum() / len(raw), b.square().sum() / len(raw), (a * b).sum() / (a.norm() * b.norm()))
    for row in rows:
        assert row[3] == pytest.approx(tuple(float(x) for x in expected))
    with pytest.raises(ValueError, match='histogram'):
        list(responses(left, right, {32: x}, {'bad': torch.zeros(3)}, factor, ridge))


def test_text_mix_separates_token_frequency_from_puzzle_weighting():
    top, row = compare(torch.tensor([4., 1., 1.], dtype=torch.float64),
                       torch.tensor([[0, 1, 0], [0, 0, 1]]), torch.tensor([[3, 0, 0], [0, 0, 1]]))
    assert top == 0 and row['increased'] == 1
    assert row['pooled_ratio'] == pytest.approx(3.25 ** .5)
    assert row['equal_puzzle_ratio'] == pytest.approx(2.5 ** .5)
    assert row['other_ratio'] == 1
    assert row['top_delta_sq'] == 3


def test_rotated_future_moment_keeps_initial_eigenspace_and_cross_terms():
    first = metric_factor(torch.diag(torch.tensor([4., .01, 1., .1], dtype=torch.float64)), .001)
    x = torch.tensor([[1., 4., 0., 0.], [0., 0., 2., 1.], [1., -1., 2., 0.]], dtype=torch.float64)
    last = metric_factor(x.T @ x / len(x), .001)
    d = torch.tensor([[1., 2., 0., -1.], [0., 1., 3., 2.]], dtype=torch.float64)
    future = d.flip(1)
    rows = list(replay(d, future, eigenbasis(first), last, .001))
    for row, keep in zip(rows, [[0, 1, 2, 3], [1], [1, 3]], strict=True):
        sub = torch.zeros_like(d)
        sub[:, keep] = d[:, keep]
        assert row['response_sq'] == pytest.approx((x @ sub.T).square().sum().item() / len(x))
        assert row['complement_sq'] == pytest.approx((x @ (d - sub).T).square().sum().item() / len(x))
        assert row['future_dot'] == pytest.approx(((x @ sub.T) * (x @ future.T)).sum().item() / len(x))
        assert row['input_trace'] == pytest.approx(x[:, keep].square().sum().item() / len(x))
    assert rows[0]['response_sq'] != pytest.approx(rows[-1]['response_sq'] + rows[-1]['complement_sq'])


def test_paired_probe_identity_and_filter():
    variance = torch.tensor([0., .001, 1., 6.], dtype=torch.float64)
    f = metric_factor(variance.diag(), .001)
    mean, ridge = mean_and_ridge(f, .001)
    assert mean == pytest.approx(variance.mean().item())
    d = torch.tensor([[1., 2., 0., -1.], [0., 1., 3., 2.]], dtype=torch.float64)
    low = low_filter(d.T, f, ridge)
    ref = d * (ridge / (variance + ridge))
    torch.testing.assert_close(low.T, ref)
    w, r = measure(low, f, ridge)
    torch.testing.assert_close(w.sum(), ref.square().sum())
    torch.testing.assert_close(r.sum(), (ref.square() * variance).sum())
    assert fidelity(d, d, f, .001)['cosine'] == pytest.approx(1)


def test_query_hook_replaces_only_local_queries():
    q = torch.tensor([[1., 2., 3.], [0., 0., .001]])
    x = torch.tensor([[1., 0., 1.], [0., 1., 1.]], dtype=torch.bfloat16)
    fused = torch.arange(12, dtype=x.dtype).view(2, 6)
    result, bias = replace_query(SimpleNamespace(replayed_query=q), (x,), (fused, None))
    assert bias is None
    torch.testing.assert_close(result[:, :2], (x.float() @ q.T).bfloat16())
    torch.testing.assert_close(result[:, 2:], fused[:, 2:])


def test_removal_effect_is_paired_within_puzzle():
    from experiments.query_ablation.effects import discordance, interval

    assert discordance([0] * 10)['exact_p'] == 1.
    assert discordance([1] * 5 + [0] * 10) == dict(fixed=5, lost=0, exact_p=.0625)
    assert discordance([1, -1])['exact_p'] == 1.
    result = interval([0, -1, 0, 1, -1])
    assert result['effect_pp'] == pytest.approx(-20)
    assert result['lo_pp'] < -20 < result['hi_pp']


def test_pooled_rms_counts_output_coordinates():
    from experiments.summarize_early_replay import summarize

    rows = [dict(matrix=name, arm='iam', metric=step, band=band, half=h, outputs=width, weight_sq=1,
                 response_sq=step * h * (1 if band == 'low' else 4))
            for name, width in [('a', 1), ('b', 5)] for step in [1, 4]
            for h in [1, 2] for band in ['all', 'low']]
    pooled = list(summarize(rows, 2, (1, 4), ('iam',)))
    assert pooled[0]['rms'] == pytest.approx(2 ** .5)
    assert pooled[1]['filtered_ratio'] == pytest.approx(2)
    assert pooled[1]['energy_percent'] == pytest.approx(25)
    with pytest.raises(ValueError):
        list(summarize(rows[:-1], 2, (1, 4), ('iam',)))


def test_adamw_uses_iam_basis_and_its_own_displacement(tmp_path):
    adam, iam = tmp_path / 'adamw', tmp_path / 'iam'
    base = torch.ones(2, 4)

    def policy(folder, weights):
        folder.mkdir(parents=True, exist_ok=True)
        save_file({QUERY: weights.bfloat16()}, folder / 'model.safetensors')

    for arm in (adam, iam):
        policy(arm / 'base_model', base)
        (arm / 'run.json').write_text(json.dumps(dict(env='kk', config=dict(model='qwen'))))
    delta = torch.tensor([[1., 2., 3., 4.], [5., 6., 7., 8.]])
    policy(adam / 'trajectory/global_step_100', base + delta)
    policy(adam / 'trajectory/global_step_500', base + 2 * delta)
    initial, final = iam / 'native-40', iam / 'resume/checkpoint-500'
    for step, folder, diagonal in [(40, initial, [3., 1., 2., 4.]), (500, final, [1., 4., 3., 2.])]:
        policy(folder, base)
        factor = metric_factor(torch.tensor(diagonal).diag(), .001)
        group = dict(params=[1], step_index=step, refresh=16, iam=True, damping=.001)
        torch.save(dict(param_groups=[group], state={1: dict(master=base, factor=factor)}), folder / 'optimizer.pt')
    out = tmp_path / 'parts'
    extract(adam, initial, out, iam)
    for cut, mask in [(25, [0, 1, 0, 0]), (50, [0, 1, 1, 0])]:
        projected = torch.load(out / f'low{cut}.pt', weights_only=True)
        torch.testing.assert_close(projected, delta * torch.tensor(mask))
    saved = tmp_path / 'basis.pt'
    eye = torch.eye(4, dtype=torch.float64)
    torch.save({25: eye[:, [1]], 50: eye[:, [1, 2]]}, saved)
    alternate = tmp_path / 'recovered'
    extract(adam, saved, alternate, iam, recovered=True)
    for name in ['low25.pt', 'low50.pt']:
        torch.testing.assert_close(torch.load(out / name, weights_only=True),
                                   torch.load(alternate / name, weights_only=True))
    policy(iam / 'base_model', base + 1)
    with pytest.raises(ValueError, match='base query'):
        extract(adam, initial, tmp_path / 'mismatch', iam)


def test_recovered_query_subspace_needs_full_rank_and_the_correct_policy():
    from experiments.query_ablation.recover import recover_basis

    delta = torch.tensor([[1., 2., 3., 4.], [4., -2., 2., 3.], [1., 0., 1., 0.]], dtype=torch.float64)
    basis = torch.tensor([[1., 1.], [1., -1.], [1., 1.], [1., -1.]], dtype=torch.float64) / 2
    component = (delta @ basis) @ basis.T
    recovered, info = recover_basis(delta, component.float().double(), 2)
    torch.testing.assert_close(recovered @ recovered.T, basis @ basis.T)
    assert info['rank'] == 2
    with pytest.raises(ValueError, match='Cannot identify'):
        recover_basis(delta, component, 3)
    with pytest.raises(ValueError, match='disagrees'):
        recover_basis(2 * delta, component, 2)
