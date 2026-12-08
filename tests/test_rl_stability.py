import json

import pytest
import torch
from safetensors.torch import save_file

from experiments.master_policy_geometry import measure
from experiments.rl_stability import METRICS, audit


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
    save_file({'weight': initial}, end / 'model.safetensors')
    with pytest.raises(ValueError, match='rounded master'):
        list(measure(*args))
