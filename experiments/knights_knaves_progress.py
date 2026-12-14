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


def role_accuracy(items, tags):
    """Keep the same scorable puzzles and individual roles at every selected step."""
    common = [row for row in items.values() if all(row[t + '_roles'] for t in tags)]
    people = sum(len(row['gold_roles']) for row in common)
    if not people:
        raise ValueError('No assignments scorable throughout the selected checkpoints')
    for tag in tags:
        errors = [sum(a != b for a, b in zip(r[tag + '_roles'], r['gold_roles'], strict=True))
                  for r in common]
        yield {'Update': 0 if tag == 'base' else int(tag.removeprefix('raw-')),
               'Puzzles': len(common), 'People': people, 'Solved': errors.count(0),
               'One error': errors.count(1), 'Roles correct': people - sum(errors),
               'Whole puzzle': 100 * errors.count(0) / len(common),
               'Individual role': 100 * (people - sum(errors)) / people}


def plot_roles(root, items, checkpoints):
    rows = list(role_accuracy(items, checkpoints))
    table = root / 'role-accuracy.tsv'
    write_table(table, rows)
    subset = rows[0]
    subprocess.run([
        'kuva', 'line', str(table), '--x', 'Update', '--y', 'Whole puzzle,Individual role', '--legend',
        '--title', 'Accuracy on puzzles scorable at every checkpoint',
        '--subtitle', f"The same {subset['Puzzles']} puzzles and {subset['People']:,} roles throughout training",
        '--x-label', 'GRPO updates', '--y-label', 'Correct (%)', '--x-min', '0', '--x-max', '500',
        '--y-min', '0', '--y-max', '100', '--stroke-width', '3', '--palette', 'wong',
        '--width', '850', '--height', '405', '--na-strategy', 'error',
        '-o', str(root / 'role-accuracy.svg')
    ], check=True)


def report(root, size):
    items = outcomes(root / 'puzzle-outcomes.tsv')
    checkpoints = {tag: scores(items, tag) for tag in ordinary_checkpoints(size)}
    write_table(root / 'checkpoint-transitions.tsv', list(transitions(checkpoints)))
    plot_roles(root, items, checkpoints)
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
