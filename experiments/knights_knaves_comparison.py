"""Compare two regraded runs by whether both policies supplied a complete role assignment."""
import argparse
import csv
from pathlib import Path
import subprocess

from experiments.knights_knaves_grid import paired_counts
from experiments.knights_knaves_outcomes import write_table


def outcomes(path):
    with path.open(newline='') as f:
        rows = list(csv.DictReader(f, delimiter='\t'))
    items = {row['question_id']: row for row in rows}
    if len(items) != len(rows) or len(items) != 498:
        raise ValueError(f'Expected 498 distinct 4B puzzles in {path}')
    return items


def scores(items, tag):
    result = {}
    for key, row in items.items():
        roles = row[tag + '_roles']
        correct = roles == row['gold_roles']
        if int(row[tag + '_correct']) != correct:
            raise ValueError(f'Role assignment and score disagree at {tag}/{key}')
        result[key] = dict(correct=correct, parsed=bool(roles))
    return result


def compare(root):
    iam, adam = (outcomes(root / arm / 'puzzle-outcomes.tsv') for arm in ('iam', 'adamw'))
    if iam.keys() != adam.keys() or any(iam[k]['gold_roles'] != adam[k]['gold_roles'] for k in iam):
        raise ValueError('Runs have different puzzles or answer keys')
    rows, components = [], []
    for tag in ('base', 'raw-75', 'raw-500'):
        left, right = scores(iam, tag), scores(adam, tag)
        both = {k for k in iam if left[k]['parsed'] and right[k]['parsed']}
        one = {k for k in iam if left[k]['parsed'] != right[k]['parsed']}
        gap = {}
        for label, keys in [('All puzzles', iam.keys()), ('One scorable', one), ('Both scorable', both)]:
            iam_correct = sum(left[k]['correct'] for k in keys)
            adam_correct = sum(right[k]['correct'] for k in keys)
            gap[label] = adam_correct - iam_correct
            adam_only = sum(right[k]['correct'] and not left[k]['correct'] for k in keys)
            iam_only = sum(left[k]['correct'] and not right[k]['correct'] for k in keys)
            rows.append(dict(checkpoint=tag, subset=label, puzzles=len(keys), iam_correct=iam_correct,
                             adamw_correct=adam_correct, iam_only=iam_only, adamw_only=adam_only,
                             adamw_net=gap[label]))
        if gap['All puzzles'] != gap['One scorable'] + gap['Both scorable']:
            raise ValueError(f'Unaccounted correct answers at {tag}')
        if tag != 'base':
            components.append({'GRPO checkpoint': f"Step {tag.split('-')[1]}",
                               'Only one scorable': gap['One scorable'], 'Both scorable': gap['Both scorable']})
        print(tag, paired_counts(right, left))
    write_table(root / 'matched-ordinary.tsv', rows)
    path = root / 'gap-components.tsv'
    write_table(path, components)
    subprocess.run([
        'kuva', 'bar', str(path), '--label-col', 'GRPO checkpoint', '--y', 'Only one scorable,Both scorable',
        '--title', 'Where did AdamW gain correct answers?',
        '--subtitle', 'AdamW minus Input-Aware Muon on 498 logic puzzles, grouped by answer completeness',
        '--y-label', 'Net additional puzzles solved', '--palette', 'wong', '--bar-width', '0.65',
        '--width', '850', '--height', '395', '--na-strategy', 'error', '-o', str(root / 'gap-components.svg')
    ], check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    compare(parser.parse_args().results)
