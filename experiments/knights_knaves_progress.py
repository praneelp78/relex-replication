"""Compare exact assignments before and after GRPO on the same held-out puzzles."""
import argparse
from itertools import combinations
from pathlib import Path
import subprocess

from experiments.knights_knaves_comparison import outcomes, scores
from experiments.knights_knaves_grid import paired_counts
from experiments.knights_knaves_outcomes import ordinary_checkpoints, write_table


def transitions(checkpoints):
    for (before, left), (after, right) in combinations(checkpoints.items(), 2):
        both = [k for k in left if left[k]['parsed'] and right[k]['parsed']]
        for label, keys in [('all', left.keys()), ('both scorable', both)]:
            if len(keys) < 2:
                raise ValueError(f'Too few {label} puzzles for a paired interval at {before} and {after}')
            first = {k: left[k] for k in keys}
            last = {k: right[k] for k in keys}
            yield dict(before=before, after=after, subset=label, puzzles=len(keys),
                       before_correct=sum(x['correct'] for x in first.values()),
                       after_correct=sum(x['correct'] for x in last.values()),
                       **paired_counts(last, first))


def report(root, size):
    items = outcomes(root / 'puzzle-outcomes.tsv')
    checkpoints = {tag: scores(items, tag) for tag in ordinary_checkpoints(size)}
    write_table(root / 'checkpoint-transitions.tsv', list(transitions(checkpoints)))
    rows = []
    for tag, scored in checkpoints.items():
        step = 0 if tag == 'base' else int(tag.removeprefix('raw-'))
        rows.append({'Update': step, 'Solved': sum(x['correct'] for x in scored.values()),
                     'Scorable': sum(x['parsed'] for x in scored.values())})
    table = root / 'held-out-counts.tsv'
    write_table(table, rows)
    subprocess.run([
        'kuva', 'line', str(table), '--x', 'Update', '--y', 'Solved,Scorable', '--legend',
        '--title', 'Correct and scorable assignments on 498 held-out puzzles',
        '--x-label', 'GRPO updates', '--y-label', 'Puzzles', '--x-min', '0', '--x-max', '500',
        '--y-min', '0', '--y-max', '500', '--stroke-width', '3', '--palette', 'wong',
        '--width', '850', '--height', '405', '--na-strategy', 'error',
        '-o', str(root / 'held-out-counts.svg')
    ], check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', type=Path)
    parser.add_argument('--size', choices=('4b', '8b'), required=True)
    args = parser.parse_args()
    report(args.arm, args.size)
