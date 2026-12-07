import json

import pytest
import torch
from safetensors.torch import save_file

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
