"""Paired MATH effects of moving the first MLP or the rest of the policy from update 200 to 300."""
import argparse
import csv
import json
from math import isclose, sqrt
from pathlib import Path
from statistics import mean, stdev

from experiments.paired_results import records


def load_cell(folder, manifest_path, relative_model):
    hashes = {name: digest for digest, name in (line.split(None, 1) for line in manifest_path.read_text().splitlines())}
    return load_outcomes(folder, hashes[relative_model])


def load_outcomes(folder, weight_sha256, *, repetition=False):
    evaluation = json.loads((folder / 'evaluation.json').read_text())
    if evaluation['env'] != 'math' or evaluation['model']['files']['model.safetensors'] != weight_sha256:
        raise ValueError(f'Incorrect model or task in {folder}')
    scores = records(folder / 'scores.jsonl')
    gens = records(folder / 'generations.jsonl')
    if len(scores) != 5000 or scores.keys() != gens.keys():
        raise ValueError(f'Incomplete MATH evaluation in {folder}')
    labels = {i: row['gold_answer'] for i, row in scores.items()}
    correct = {i: row['correct'] for i, row in scores.items()}
    if any(type(x) is not bool for x in correct.values()):
        raise ValueError(f'Invalid item scores in {folder}')
    # Use the same definition as the ordinary evaluate.py headline cap rate.
    caps = {i: row['finish_reason'] == 'length' and row['output_tokens'] >= row['output_cap'] for i, row in gens.items()}
    summary = json.loads((folder / 'summary.json').read_text())
    if (summary['questions'] != len(scores) or sum(correct.values()) != summary['correct'] or
            not isclose(mean(caps.values()), summary['cap_hit_rate'], abs_tol=1e-12)):
        raise ValueError(f'Per-item scores disagree with summary at {folder}')
    common = evaluation['config'], {k: v for k, v in evaluation['model']['files'].items() if k != 'model.safetensors'}
    outcomes = {'accuracy': correct, 'output_cap': caps}
    if repetition:
        from relex_replication.analyze import is_heavy_repetition
        outcomes['heavy_repetition'] = {i: is_heavy_repetition(row['response']) for i, row in gens.items()}
    return common, labels, outcomes


def effects(cells, names=('first_mlp_at_rest_200', 'first_mlp_at_rest_300', 'rest_at_first_mlp_200',
                         'rest_at_first_mlp_300', 'interaction')):
    # Indices give (rest of model, first MLP), both in increasing checkpoint order.
    original, early_swap, late_swap, final = cells
    at_200 = [b - a for a, b in zip(original, early_swap, strict=True)]
    at_300 = [d - c for c, d in zip(late_swap, final, strict=True)]
    rest_at_200 = [c - a for a, c in zip(original, late_swap, strict=True)]
    rest_at_300 = [d - b for b, d in zip(early_swap, final, strict=True)]
    interaction = [y - x for x, y in zip(at_200, at_300, strict=True)]
    for name, changes in zip(names, (at_200, at_300, rest_at_200, rest_at_300, interaction), strict=True):
        effect = 100 * mean(changes)
        width = 1.96 * 100 * stdev(changes) / sqrt(len(changes))
        yield dict(effect=name, questions=len(changes), percent_point_effect=effect, ci95_lo_pp=effect-width,
                   ci95_hi_pp=effect+width, **{f'items_delta_{k}': changes.count(k) for k in range(-2, 3)})


def analyze(audit, parent_evals):
    swaps = audit / 'first-mlp-swap-200-300'
    cells = []
    for rest, first in [(200, 200), (200, 300), (300, 200), (300, 300)]:
        if rest == first:
            folder = parent_evals / f'raw-{rest}'
            manifest = audit / 'snapshots/iam' / f'global_step_{rest}/SHA256SUMS'
            model = 'model.safetensors'
        else:
            tag = f'rest-{rest}-first-mlp-{first}'
            folder, manifest, model = swaps / tag, swaps / f'{tag}.sha256', f'{tag}/model.safetensors'
        recipe, gold, outcomes = load_cell(folder, manifest, model)
        if cells and (recipe != cells[0][0] or gold != cells[0][1]):
            raise ValueError('Evaluation recipes, assets, question identifiers, or gold answers differ')
        cells.append((recipe, gold, outcomes))
    ids = sorted(cells[0][1])
    for name in ('accuracy', 'output_cap'):
        observations = [[c[2][name][i] for i in ids] for c in cells]
        for row in effects(observations):
            yield dict(metric=name, **row)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audit', type=Path, required=True, help='shared rl-stability directory')
    p.add_argument('--parent-evals', type=Path, required=True, help='input-aware-muon/1.5b-math evaluations')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    rows = list(analyze(args.audit, args.parent_evals))
    with args.output.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
