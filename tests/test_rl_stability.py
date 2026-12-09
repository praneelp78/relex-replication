import json

import pytest
import torch
from safetensors.torch import save_file

from experiments.disjoint_directions import compare
from experiments.master_policy_geometry import measure
from experiments.rl_stability import METRICS, audit
from experiments.summarize_master_geometry import summarize


@pytest.mark.parametrize('broken', [False, True])
def test_rl_audit_reports_checkpoint_and_training_failures(tmp_path, broken):
    base = tmp_path / 'base_model'
    ckpt = tmp_path / 'resume/checkpoint-1'
    base.mkdir()
    ckpt.mkdir(parents=True)
    save_file({'weight': torch.ones(2)}, base / 'model.safetensors')
    save_file({'weight': torch.tensor([float('nan') if broken else 2., 1.])}, ckpt / 'model.safetensors')
    metric = dict.fromkeys(METRICS, 0.5)
    metric.update(step=1, grad_norm=float('inf') if broken else 1.)
    (ckpt / 'trainer_state.json').write_text(json.dumps({'global_step': 1, 'log_history': [metric]}))
    factor = torch.diag(torch.tensor([1., 0. if broken else 2.]))
    torch.save({'state': {0: {'factor': factor, 'master': torch.tensor([float('inf') if broken else 1.])}}},
               ckpt / 'optimizer.pt')
    result = audit(tmp_path, 1)
    json.dumps(result, allow_nan=False)
    assert result['nonfinite_model_elements'] == int(broken)
    assert result['nonfinite_optimizer_elements']['master'] == int(broken)
    assert result['invalid_factor_diagonals'] == int(broken)
    assert result['nonfinite_training_metrics'] == ([[1, 'grad_norm']] if broken else [])
    expected = None if broken else pytest.approx(2 ** -.5)
    assert result['relative_weight_displacement'] == expected


def test_kl_metric_is_optional_only_with_zero_kl_penalty(tmp_path):
    ckpt = tmp_path / 'resume/checkpoint-1'
    ckpt.mkdir(parents=True)
    base = tmp_path / 'base_model'
    base.mkdir()
    for folder in (base, ckpt):
        save_file({'weight': torch.ones(1)}, folder / 'model.safetensors')
    torch.save({'state': {}}, ckpt / 'optimizer.pt')
    metric = {key: 1.0 for key in METRICS if key != 'kl'}
    (ckpt / 'trainer_state.json').write_text(json.dumps({'global_step': 1, 'log_history': [dict(step=1, **metric)]}))
    config = tmp_path / 'run.json'
    config.write_text(json.dumps({'config': {'training': {'grpo': {'beta': 0.0}}}}))
    assert 'kl' not in audit(tmp_path, 1)['history'][0]
    config.write_text(json.dumps({'config': {'training': {'grpo': {'beta': 0.1}}}}))
    with pytest.raises(ValueError, match='Expected KL'):
        audit(tmp_path, 1)


def test_rounded_policy_and_master_can_have_opposite_direction(tmp_path):
    base = tmp_path / 'base'
    base.mkdir()
    initial = torch.tensor([[1., -2.], [-1., 2.]], dtype=torch.bfloat16)
    save_file({'weight': initial}, base / 'model.safetensors')
    shifts = [torch.tensor([[0.0040, 0.0048], [-0.0010, 0.0085]]),
              torch.tensor([[0.0035, 0.0080], [-0.0025, 0.0081]])]
    for step, shift in zip((10, 20), shifts, strict=True):
        checkpoint = tmp_path / f'checkpoint-{step}'
        checkpoint.mkdir()
        master = initial.float() + shift
        save_file({'weight': master.bfloat16()}, checkpoint / 'model.safetensors')
        group = dict(iam=True, step_index=step, refresh=16, params=[0])
        torch.save({'param_groups': [group], 'state': {0: dict(master=master, factor=torch.eye(2))}},
                   checkpoint / 'optimizer.pt')
    start, end = tmp_path / 'checkpoint-10', tmp_path / 'checkpoint-20'
    args = (base, start, end, start, ['weight'], 128, 7)
    raw, output = measure(*args)
    for row in (raw, output):
        assert row['master_changed'] == 4 and row['policy_changed'] == 1
        assert row['master_prior_interval_dot'] > 0 and row['policy_prior_interval_dot'] < 0
    middle = initial.float() + shifts[0]
    outer = (initial.float() + shifts[1]).bfloat16()
    before = middle.double() - initial
    after = outer.double() - middle
    assert raw['master_boundary_interval_sq'] == after.square().sum().item()
    assert raw['master_boundary_prior_interval_dot'] == (before * after).sum().item()
    pooled = summarize([raw], 'all')
    earlier = middle.bfloat16().double() - initial
    later = (initial.float() + shifts[1]).double() - middle.bfloat16()
    assert pooled['policy_middle_master_end_cosine'] == pytest.approx(
        (earlier * later).sum().item() / (earlier.norm() * later.norm()).item())
    save_file({'weight': initial}, end / 'model.safetensors')
    with pytest.raises(ValueError, match='rounded master'):
        list(measure(*args))


def test_shared_and_disjoint_checkpoint_directions():
    a, b, c = torch.tensor([[2., 0.], [2., 3.], [3., 1.]])

    def row(start, end):
        delta = end - start
        return dict(policy_prior_sq=start.dot(start), policy_interval_sq=delta.dot(delta),
                    policy_prior_interval_dot=start.dot(delta))

    ab, bc, ac = row(a, b), row(b, c), row(a, c)
    a_bc, ab_bc, _, _, _, _, b_bc = compare(ab, bc, ac, 'policy')
    assert a_bc == a.dot(c - b) == 2
    assert ab_bc == (b - a).dot(c - b) == -6
    assert b_bc == b.dot(c - b) == -4
    ac['policy_interval_sq'] += 1
    with pytest.raises(ValueError, match='inner-product identity'):
        compare(ab, bc, ac, 'policy')
