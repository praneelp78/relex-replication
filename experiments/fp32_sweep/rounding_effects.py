"""Measure the effect of rounding the hidden unit step first at the reference distance."""
import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from experiments.fp32_sweep.compare import load_evaluation, served_distance
from experiments.fp32_sweep.directions import ARMS
from experiments.fp32_sweep.item_outcomes import write_tsv


def effects(fp32, rounded):
    audit = json.loads((rounded / 'checkpoint-audit.json').read_text())
    pair, = audit['pairs']
    if pair['radius'] != 1.0:
        raise ValueError('The four-way audit must use the central radius')
    recipes, deltas = [], {}
    for arm in ARMS:
        outcomes = []
        for folder, hashes, round_first in [(fp32, pair['reference_files'], False), (rounded, pair['model_files'], True)]:
            geometry = json.loads((folder / 'geometry.json').read_text())
            distance, = [d for d in json.loads((folder/f'{arm}-distances.json').read_text()) if d['radius_multiple'] == 1]
            if (geometry['gradient_sha256'] != audit['gradient_sha256']
                    or distance.get('hidden_step_rounded_before_scaling', False) != round_first):
                raise ValueError(f'Wrong gradient or rounding condition for {arm} at {folder}')
            served_distance(folder, arm, 1.0)
            answers, recipe = load_evaluation(folder / arm / '1.0', hashes[arm])
            recipes.append(recipe)
            outcomes.append(answers)
        direct, early = outcomes
        deltas[arm] = [early[k] - direct[k] for k in sorted(direct)]
    if any(recipe != recipes[0] for recipe in recipes[1:]):
        raise ValueError('Question IDs, gold answers, assets or evaluation recipes differ')
    deltas['input_aware_minus_muon'] = [i - m for i, m in zip(deltas['input_aware_muon'], deltas['muon'], strict=True)]
    for name, differences in deltas.items():
        effect = 100 * mean(differences)
        margin = 196 * stdev(differences) / len(differences)**0.5
        yield dict(effect=name, questions=len(differences), rounded_minus_fp32_pp=effect,
                   paired_ci95_low_pp=effect-margin, paired_ci95_high_pp=effect+margin,
                   **{f'items_delta_{n}': differences.count(n) for n in range(-2, 3)})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('fp32', 'rounded', 'output'):
        p.add_argument('--' + key, type=Path, required=True)
    args = p.parse_args()
    write_tsv(args.output, list(effects(args.fp32, args.rounded)))
