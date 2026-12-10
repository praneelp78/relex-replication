"""Compare two regraded runs by whether both policies supplied a complete role assignment."""
import argparse
import csv
import math
from pathlib import Path
import statistics
import subprocess

from experiments.knights_knaves_grid import paired_counts
from experiments.knights_knaves_outcomes import write_table
from experiments.paired_results import records
from relex_replication.data import sha256_file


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


def scale_gains(root, evaluations):
    """Pair each projection with its own step 75 before comparing the two effects."""
    arms = ('iam', 'adamw')
    digests = {}
    for arm in arms:
        with (root / arm / 'full-grid.tsv').open(newline='') as stream:
            for row in csv.DictReader(stream, delimiter='\t'):
                digests[arm, row['setting']] = row['scores_sha256']

    def checked(arm, tag):
        path = evaluations / arm / tag / 'scores.jsonl'
        if sha256_file(path) != digests[arm, tag]:
            raise ValueError(f'Scores differ from the regraded grid at {path}')
        return records(path)

    base = {arm: checked(arm, 'raw-75') for arm in arms}
    keys = base['iam'].keys()
    results = []
    for scale in ('0.15', '0.3', '0.5', '0.75', '1', '1.5'):
        tag = 'prefix-75' if scale == '1' else 'scale-' + scale
        changes = {}
        row = dict(scale=scale, puzzles=len(keys))
        for arm in arms:
            before, after = base[arm], checked(arm, tag)
            if len(keys) != 498 or before.keys() != keys or after.keys() != keys:
                raise ValueError(f'Unmatched puzzles for {arm}/{tag}')
            changes[arm] = {k: int(after[k]['correct']) - int(before[k]['correct']) for k in keys}
            common = [k for k in keys if before[k]['reward'] in (-0.5, 3) and after[k]['reward'] in (-0.5, 3)]
            row[arm + '_net'] = sum(changes[arm].values())
            row[arm + '_both_scorable'] = len(common)
            row[arm + '_net_both_scorable'] = sum(changes[arm][k] for k in common)
        # Four scores belong to each puzzle. Preserve their covariance in the interval.
        deltas = [changes['adamw'][k] - changes['iam'][k] for k in keys]
        diff = 100 * statistics.mean(deltas)
        half = 1.96 * 100 * statistics.stdev(deltas) / math.sqrt(len(keys))
        row.update(adamw_minus_iam_gain_pp=diff, paired_95_lo=diff - half, paired_95_hi=diff + half)
        results.append(row)
    write_table(root / 'scale-gains.tsv', results)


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
    parser.add_argument('--evaluations', type=Path, help='Directory containing iam/ and adamw/ evaluation files')
    args = parser.parse_args()
    compare(args.results)
    if args.evaluations:
        scale_gains(args.results, args.evaluations)
