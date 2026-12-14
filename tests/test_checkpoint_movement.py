import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from experiments.checkpoint_gram import measure
from experiments.checkpoint_responses import response_grams
from experiments.knights_knaves_progress import role_accuracy
from experiments.summarize_checkpoint_movement import alignment, equal_blocks, summarize
from relex_replication.extrapolate import TensorStore


def test_role_accuracy_keeps_the_same_people():
    items = {
        'a': dict(gold_roles='101', base_roles='100', **{'raw-100_roles': '101'}),
        'b': dict(gold_roles='11', base_roles='', **{'raw-100_roles': '11'}),
    }
    before, after = role_accuracy(items, ['base', 'raw-100'])
    assert before['Puzzles'] == after['Puzzles'] == 1
    assert before['Roles correct'] == 2 and before['One error'] == 1
    assert after['Whole puzzle'] == 100 and after['People'] == 3


def test_checkpoint_motion_matches_direct_products(tmp_path):
    names = ['model.layers.0.mlp.gate_proj.weight', 'model.layers.0.mlp.up_proj.weight']
    weights = torch.tensor([[[1., 2.], [0., 2.]], [[2., 3.], [0., 1.]],
                            [[2., 3.], [1., 3.]], [[1., 2.], [3., 4.]]], dtype=torch.bfloat16)
    stores = []
    for i, weight in enumerate(weights):
        folder = tmp_path / str(i)
        folder.mkdir()
        save_file({k: weight.clone() for k in names}, folder / 'model.safetensors')
        stores.append(TensorStore(folder))
    probes = torch.tensor([[1., 2., 3., 4.], [2., 4., -2., 1.]])
    grams = response_grams(stores, names[0], weights[-1].float(), probes)
    with pytest.raises(ValueError, match='Master'):
        response_grams(stores, names[0], weights[0].float(), probes)
    # A control optimizer uses IAM's metric and master, while scoring its own trajectory.
    borrowed = response_grams(stores, names[0], weights[0].float(), probes, metric_policy=stores[0])
    torch.testing.assert_close(borrowed, grams)
    record = measure(stores, names[0])
    steps = [0, 55, 100, 200]
    raw = dict(steps=steps, tensors=dict.fromkeys(names, record))
    projected = dict(steps=steps, probes=4, metric_update=193,
                     tensors=dict.fromkeys(names, dict(elements=4, outputs=2, grams=grams.tolist())))
    w = weights.float()
    audit = dict(optimizer_tensor_counts=dict(factor=2), model_elements=8, changed_model_elements=4,
                 relative_weight_displacement=float((w[-1] - w[0]).norm() / w[0].norm()))
    first, last = summarize(raw, projected, audit)
    changes = (w[[0, 2, 3]] @ probes).diff(dim=0).flatten(1).double()
    np.testing.assert_allclose([first['output_rms'], last['output_rms']],
                               changes.square().mean(1).sqrt().numpy())
    assert last['output_vs_prior'] == pytest.approx(torch.cosine_similarity(*changes, dim=0).item())
    assert last['hidden_weight_norm'] == pytest.approx((2 * (w[3] - w[2]).square().sum()).sqrt().item())
    assert last['hidden_vs_prior_with_gap'] is None
    assert alignment(np.eye(3), 0, 1, 2) == 0
    with pytest.raises(ValueError):
        equal_blocks(steps, np.eye(3), 60)
