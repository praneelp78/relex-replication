import numpy as np
import pytest
import torch

from experiments.pretraining_rays import probe
from experiments.pretraining_rays.select import select


def test_stream_keeps_targets_inside_disjoint_blocks():
    blocks = np.arange(300, dtype=np.uint16).reshape(60, 5)
    train, dev = [torch.cat(list(probe.stream(blocks, 4, 2, lo, hi, 1, "cpu"))) for lo, hi in [(0, 40), (40, 50)]]
    assert train.max() < dev.min()
    assert len(torch.unique(train[:, 0])) == 8
    assert torch.all(train[:, 1:] - train[:, :-1] == 1)


def test_operator_radius_and_ordinary_weight_restoration(monkeypatch):
    layer = torch.nn.Linear(3, 2, bias=False)
    base = torch.ones_like(layer.weight)
    delta = torch.tensor([[0.25, 0., 0.], [0., 0.5, 0.]])
    factor = torch.diag(torch.tensor([1., 3., 0.5]))
    with torch.no_grad():
        layer.weight.copy_(base + delta)
    ordinary = layer.weight.detach().clone()
    monkeypatch.setattr(probe, "language_loss", lambda model, batch: model.weight.sum() + batch)
    radii, stored, curve = probe.loss_curve(layer, [layer], [base], [factor], [1., 2.], [torch.eye(3)])
    assert radii[0] == pytest.approx(1.5 * (3 / 2)**0.5)
    assert stored[0] == pytest.approx(0.5 * (3 / 2)**0.5)
    expected = [1., 0., *(r / radii[0] for r in probe.RADII)]
    for point, scale in zip(curve, expected, strict=True):
        assert point["realized_radius"] == pytest.approx(scale * radii[0], abs=3e-7)
        assert point["losses"] == pytest.approx([7 + scale * 0.75, 8 + scale * 0.75])
    assert torch.equal(layer.weight, ordinary)

    def fail_on_zero(model, _):
        if torch.equal(model.weight, base):
            raise RuntimeError("interrupted measurement")
        return model.weight.sum()
    monkeypatch.setattr(probe, "language_loss", fail_on_zero)
    with pytest.raises(RuntimeError, match="interrupted measurement"):
        probe.loss_curve(layer, [layer], [base], [factor], [1.])
    assert torch.equal(layer.weight, ordinary)


@pytest.mark.parametrize(("winner", "mixed", "decision"), [
    (0.003, False, "confirm"), (max(probe.RADII), False, "extend-grid"), (0.003, True, "stop")])
def test_check_steps_cannot_select_the_radius(winner, mixed, decision):
    probes = []
    for index, step in enumerate(probe.PROBE_STEPS):
        reject = mixed and index in (1, 3)
        points = [dict(kind="ordinary", losses=[3.] * 4)]
        for r in probe.RADII:
            loss = (2.9 if not reject else 3.3) if r == winner else 3.1
            points.append(dict(kind="fixed-radius", target_radius=r, losses=[loss] * 4))
        probes.append(dict(step=step, curve=points, diagnostic_seconds=0.2))
    report = select(dict(probes=probes, history=[dict(training_seconds=1.)]))
    assert report["radius"] == winner and report["decision"] == decision
    assert report["check_steps"] == list(probe.PROBE_STEPS[1::2])


def test_online_rescaling_uses_one_multiplier_and_leaves_auxiliary_untouched():
    from experiments.pretraining_rays.followup import rescale_hidden

    layers = [torch.nn.Linear(3, 2), torch.nn.Linear(2, 1)]
    before = [torch.zeros_like(l.weight) for l in layers]
    with torch.no_grad():
        layers[0].weight.copy_(torch.tensor([[2., 0., 0.], [0., 1., 0.]]))
        layers[1].weight.copy_(torch.tensor([[0.25, 0.]]))
    ordinary = [l.weight.detach().clone() for l in layers]
    biases = [l.bias.detach().clone() for l in layers]
    factors = [torch.diag(torch.tensor([2., 1., 1.])), torch.eye(2)]
    target = 0.12
    multiplier = rescale_hidden(layers, before, factors, target)
    assert multiplier == pytest.approx(target / (4 * (3 / 2)**0.5))
    assert max(probe.layer_radii([l.weight for l in layers], factors)) == pytest.approx(target)
    for l, w, b in zip(layers, ordinary, biases, strict=True):
        torch.testing.assert_close(l.weight, multiplier * w)
        assert torch.equal(l.bias, b)
