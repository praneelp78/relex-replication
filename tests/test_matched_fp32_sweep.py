import json
from math import sqrt
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn

from experiments.fp32_sweep.capture import Capture
from experiments.fp32_sweep.directions import ARMS, RADII, directions, prepare
from experiments.fp32_sweep.materialize import main as materialize, served_weight
from relex_replication.input_aware_muon import InputAwareMuon


def test_isotropic_ellipsoid_only_scales_plain_muon():
    torch.manual_seed(4)
    g = torch.randn(16, 24)
    a, b = directions(g, torch.eye(24)*3, torch.zeros_like(g), 0.4, 0)
    torch.testing.assert_close(a, 3*b, rtol=2e-5, atol=2e-6)


def test_first_direction_survives_until_scaling():
    w = torch.tensor([1.0], dtype=torch.bfloat16)
    d = torch.tensor([1e-6])
    assert served_weight(w, d, 1).item() == 1
    assert served_weight(w, d, 10000).item() > 1


@pytest.mark.parametrize('round_first', [False, True])
def test_actual_matched_distances_and_shared_auxiliaries(tmp_path, round_first):
    torch.manual_seed(22)
    model = nn.Linear(96, 64).bfloat16()
    base, capture, dest, models = [tmp_path / s for s in ('base', 'capture', 'directions', 'models')]
    base.mkdir()
    save_file(model.state_dict(), base / 'model.safetensors')
    opt = InputAwareMuon(model, {'weight'}, lr=1e-4 if round_first else 1e-6, weight_decay=0.01)
    x = (torch.randn(192, 96) * torch.linspace(0.4, 4, 96)).bfloat16()
    with opt.observe(torch.ones(192, dtype=torch.bool)):
        model(x).float().square().mean().backward()
    opt.step()
    Capture(capture).on_optimizer_step(SimpleNamespace(world_size=1, adam_epsilon=1e-8),
        SimpleNamespace(global_step=0, is_world_process_zero=True), None, model=model, optimizer=opt)
    prepare(base, capture, dest, 'cpu')
    L = load_file(capture / 'weight.safetensors')['L']
    initial = load_file(base / 'model.safetensors')['weight'].float()
    for arm in ARMS:
        materialize(['--base', str(base), '--capture', str(capture), '--directions', str(dest),
                     '--output', str(models), '--arm', arm, '--device', 'cpu'] +
                    (['--round-first'] if round_first else []))
        for row in json.loads((models / arm / 'distances.json').read_text()):
            updated = load_file(models/arm/str(row['radius_multiple'])/'model.safetensors')['weight'].float()
            rms = torch.linalg.norm((updated-initial) @ L).item()/sqrt(initial.shape[0])
            assert rms == pytest.approx(row['target_rms'], rel=0.0025)
            if round_first:
                delta = load_file(dest / 'weight.safetensors')[arm]
                rounded = (initial + delta).bfloat16().float() - initial
                expected = torch.add(initial, rounded, alpha=row['hidden_multiplier']).bfloat16()
                assert torch.equal(updated, expected.float())
    for mult in ((1.0,) if round_first else RADII):
        a, b = [load_file(models/arm/str(mult)/'model.safetensors') for arm in ARMS]
        assert torch.equal(a['bias'], b['bias'])
        assert not torch.equal(a['weight'], b['weight'])
