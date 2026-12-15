import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from experiments.early_response_path import grams, scan
from experiments.engram.archive import compact
from experiments.summarize_response_path import summarize


def test_halves_keep_alignment_with_asymmetric_last_block():
    rng = torch.Generator().manual_seed(91)
    x = [torch.randn(8201, 6, generator=rng) for _ in range(4)]
    steps, got = grams({3: x[2:], 1: x[:2]})
    assert steps == [1, 3]
    for i, block in enumerate(torch.stack(x).chunk(2, dim=2)):
        y = block.double().flatten(1)
        torch.testing.assert_close(got[i], (y @ y.T) / y.size(1))
    with pytest.raises(ValueError, match='even'):
        grams({1: [v[:, :5] for v in x]})


def test_dense_and_archived_trajectory_match_direct_replay(tmp_path):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    config = Qwen3Config(vocab_size=13, hidden_size=8, num_hidden_layers=1, intermediate_size=16,
                         num_attention_heads=2, num_key_value_heads=1, head_dim=4)
    model = Qwen3ForCausalLM(config)
    hidden = {name + '.weight': layer.weight.detach().bfloat16() for name, layer in model.named_modules()
              if isinstance(layer, torch.nn.Linear) and layer is not model.get_output_embeddings()}
    checkpoint = tmp_path / 'checkpoint-4'
    checkpoint.mkdir()
    save_file(hidden, checkpoint / 'model.safetensors')
    states = {i: dict(master=w.float(), factor=torch.eye(w.size(1))) for i, w in enumerate(hidden.values())}
    group = dict(iam=True, params=list(states), step_index=4, refresh=2)
    torch.save(dict(state=states, param_groups=[group]), checkpoint / 'optimizer.pt')
    args = SimpleNamespace(iam=tmp_path / 'iam', adamw=tmp_path / 'adamw', checkpoint=checkpoint,
                           probes=8, seed=1, start=1, end=5, scratch=tmp_path)
    rng = torch.Generator().manual_seed(1)
    white = {name: torch.randn(w.size(1), 8, generator=rng) for name, w in hidden.items()}
    expected = {}
    for run in (args.iam, args.adamw):
        base = run / 'base_model'
        config.save_pretrained(base)
        save_file(hidden, base / 'model.safetensors')
        for step in range(1, 6):
            path = run / f'trajectory/global_step_{step}/model.safetensors'
            path.parent.mkdir(parents=True)
            weights = {name: (w + .01 * torch.randn(w.shape, generator=rng)).bfloat16()
                       for name, w in hidden.items()}
            save_file(weights, path)
            expected[run, step] = torch.cat([(weights[n].float() - w.float()) @ white[n]
                                             for n, w in hidden.items()]).double()
            if run == args.iam and step > 1:
                compact(path, run / 'trajectory/global_step_1/model.safetensors')
    rows = list(scan(args))
    assert len(rows) == 5 and rows[-1]['metric'] == 3
    for t, row in enumerate(rows, 1):
        assert row['steps'] == sorted({1, *range(max(1, t - 2), t + 1)})
        values = torch.stack([expected[arm, s] for s in row['steps'] for arm in (args.iam, args.adamw)]).flatten(1)
        torch.testing.assert_close(torch.tensor(row['grams'], dtype=torch.float64).mean(0),
                                   (values @ values.T) / values.size(1))
    args.start = 4
    assert list(scan(args)) == rows[3:]
    assert not list(tmp_path.glob('response-*'))
    assert len(list((args.iam / 'trajectory').glob('*/*.safetensors'))) == 1
    assert len(list((args.iam / 'trajectory').glob('*/*.xor.gz'))) == 4
    assert json.dumps(rows, allow_nan=False)

    for row in summarize(rows):
        start, t, half = row['start'], row['step'], row['half']
        for name, arm in [('iam', args.iam), ('adamw', args.adamw)]:
            expected[arm, 0] = torch.zeros_like(expected[arm, 1])
            moves = torch.stack([expected[arm, i] - expected[arm, i-1] for i in range(start+1, t+1)])
            if half:
                moves = moves.chunk(2, dim=-1)[half-1]
            net = moves.sum(0)
            total = moves.square().sum()
            adjacent = 2 * (moves[1:] * moves[:-1]).sum()
            apart = 2 * sum((moves[i] * moves[:i-1].sum(0)).sum() for i in range(2, len(moves)))
            assert row[f'{name}_net_rms'] == pytest.approx(net.square().mean().sqrt().item())
            assert row[f'{name}_rms_step_size'] == pytest.approx(moves.square().mean().sqrt().item())
            assert row[f'{name}_net_over_quadrature'] == pytest.approx((net.norm() / total.sqrt()).item())
            assert row[f'{name}_adjacent_over_sum_sq'] == pytest.approx((adjacent / total).item())
            assert row[f'{name}_separated_over_sum_sq'] == pytest.approx(float(apart / total))
    with pytest.raises(ValueError, match='missing'):
        list(summarize(rows[:2] + rows[3:]))
    rows[-1]['grams'][0][0][0] += 1
    with pytest.raises(ValueError, match='Probes changed'):
        list(summarize(rows))
