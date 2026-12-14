"""Compare query interventions within each puzzle, then compare that effect across time."""
import argparse
import csv
from pathlib import Path
from statistics import mean, stdev

from experiments.paired_results import records


def interval(changes):
    estimate = 100 * mean(changes)
    margin = 196 * stdev(changes) / len(changes) ** .5
    return dict(effect_pp=estimate, lo_pp=estimate - margin, hi_pp=estimate + margin)


def analyze(root):
    for cut in (50, 25):
        effects = {}
        for step in (100, 500):
            paths = [root / f'step-{step}-remove-{fraction}' for fraction in (0, cut)]
            control, intervention = (records(p / 'scores.jsonl') for p in paths)
            original, changed = (records(p / 'generations.jsonl') for p in paths)
            if len(control) != 498 or any(data.keys() != control.keys() for data in (intervention, original, changed)):
                raise ValueError(f'Mismatched puzzle IDs at {step}, cut {cut}')
            effects[step] = {k: int(intervention[k]['correct']) - int(control[k]['correct']) for k in control}
            delta = list(effects[step].values())
            yield dict(cut=cut, step=step, control=sum(r['correct'] for r in control.values()),
                       removed=sum(r['correct'] for r in intervention.values()),
                       fixed=delta.count(1), lost=delta.count(-1),
                       changed_text=sum(original[k]['response'] != changed[k]['response'] for k in control),
                       **interval(delta))
        if effects[100].keys() != effects[500].keys():
            raise ValueError('Unmatched puzzle IDs across checkpoints')
        yield dict(cut=cut, step='500 minus 100',
                   **interval([v - effects[100][k] for k, v in effects[500].items()]))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    results = list(analyze(args.root))
    with args.output.open('w') as f:
        writer = csv.DictWriter(f, fieldnames=results[0], delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(results)
