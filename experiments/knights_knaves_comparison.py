"""Compare two regraded runs by whether both policies supplied a complete role assignment."""
import argparse
import csv
import math
import statistics
import subprocess
from functools import cache
from pathlib import Path

from experiments.evaluate_grid import variants
from experiments.knights_knaves_grid import paired_counts
from experiments.knights_knaves_outcomes import ordinary_checkpoints, write_table
from experiments.paired_results import records
from relex_replication.data import sha256_file


def outcomes(path):
    with path.open(newline='') as f:
        rows = list(csv.DictReader(f, delimiter='\t'))
    items = {row['question_id']: row for row in rows}
    if len(items) != len(rows) or len(items) != 498:
        raise ValueError(f'Expected 498 distinct puzzles in {path}')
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


def scale_gains(root, evaluations, size='4b'):
    """Compare scale changes against the fitted prefix and horizon changes against actual training."""
    arms = ('iam', 'adamw')
    digests = {}
    for arm in arms:
        with (root / arm / 'full-grid.tsv').open(newline='') as stream:
            for row in csv.DictReader(stream, delimiter='\t'):
                digests[arm, row['setting']] = row['scores_sha256']

    @cache
    def checked(arm, tag):
        path = evaluations / arm / tag / 'scores.jsonl'
        if sha256_file(path) != digests[arm, tag]:
            raise ValueError(f'Scores differ from the regraded grid at {path}')
        return records(path)

    # The unit-scale projection to step 500 is already part of each evaluation grid.
    reference, unit = {'4b': ('raw-75', 'prefix-75'), '8b': ('raw-55', 'horizon-500')}[size]
    keys = checked('iam', reference).keys()

    def gain(before_tag, after_tag, **setting):
        changes = {}
        row = dict(**setting, puzzles=len(keys))
        for arm in arms:
            before, after = checked(arm, before_tag), checked(arm, after_tag)
            if len(keys) != 498 or before.keys() != keys or after.keys() != keys:
                raise ValueError(f'Unmatched puzzles for {arm}/{before_tag} and {after_tag}')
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
        return row

    names = [name for name, _, _ in variants(size, 'kk')]
    scales = {name.removeprefix('scale-'): name for name in names if name.startswith('scale-')}
    scales['1'] = unit
    results = [gain(reference, scales[scale], scale=scale) for scale in sorted(scales, key=float)]
    horizons = [name.removeprefix('horizon-') for name in names if name.startswith('horizon-')]
    matched = [gain(f'raw-{step}', f'horizon-{step}', horizon=step) for step in horizons]
    write_table(root / 'scale-gains.tsv', results)
    if matched:
        write_table(root / 'horizon-gains.tsv', matched)
        # Use one common subset for both optimizers when separating parse failures from changes in answers.
        pairs = []
        prefix = {arm: checked(arm, reference) for arm in arms}
        for tag in names:
            iam, adamw = (checked(arm, tag) for arm in arms)
            if iam.keys() != keys or adamw.keys() != keys:
                raise ValueError(f'Unmatched puzzles at {tag}')
            policies = (iam, adamw, *prefix.values())
            common = [k for k in keys if all(r[k]['reward'] in (-0.5, 3) for r in policies)]
            row = dict(setting=tag, **paired_counts(adamw, iam), four_scorable=len(common))
            for arm, policy in zip(arms, (iam, adamw), strict=True):
                row[arm + '_correct'] = sum(r['correct'] for r in policy.values())
                row[arm + '_common'] = sum(policy[k]['correct'] for k in common)
                row[arm + '_prefix_common'] = sum(prefix[arm][k]['correct'] for k in common)
            pairs.append(row)
        write_table(root / 'paired-grid.tsv', pairs)


def plot_horizons(root):
    with (root / 'paired-grid.tsv').open() as f:
        scores = {r['setting']: r for r in csv.DictReader(f, delimiter='\t')}
    rows = []
    for step in range(100, 501, 100):
        trained, projected = scores[f'raw-{step}'], scores[f'horizon-{step}']
        rows.append({'Target': step, 'IAM trained': trained['iam_correct'], 'AdamW trained': trained['adamw_correct'],
                     'IAM projected': projected['iam_correct'], 'AdamW projected': projected['adamw_correct']})
    path = root / 'projection-comparison.tsv'
    write_table(path, rows)
    subprocess.run([
        'kuva', 'line', str(path), '--x', 'Target', '--y', ','.join(list(rows[0])[1:]), '--legend',
        '--title', 'Continuing GRPO versus projecting from 55 updates',
        '--subtitle', 'Qwen3-8B-Base   /   Knights and Knaves   /   greedy decoding',
        '--x-label', 'Target update', '--y-label', 'Puzzles solved out of 498',
        '--stroke-width', '3', '--y-min', '0', '--y-max', '500', '--palette', 'category10',
        '--width', '930', '--height', '435', '--na-strategy', 'error', '-o', str(path.with_suffix('.svg')),
    ], check=True)


def compare(root, size='4b'):
    iam, adam = (outcomes(root / arm / 'puzzle-outcomes.tsv') for arm in ('iam', 'adamw'))
    if iam.keys() != adam.keys() or any(iam[k]['gold_roles'] != adam[k]['gold_roles'] for k in iam):
        raise ValueError('Runs have different puzzles or answer keys')
    rows, components = [], []
    for tag in ordinary_checkpoints(size):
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
    title = 'Where did AdamW gain correct answers?' if size == '4b' else 'Difference in puzzles solved by checkpoint'
    subprocess.run([
        'kuva', 'bar', str(path), '--label-col', 'GRPO checkpoint', '--y', 'Only one scorable,Both scorable',
        '--title', title,
        '--subtitle', 'AdamW minus Input-Aware Muon on 498 logic puzzles, grouped by answer completeness',
        '--y-label', 'Net additional puzzles solved', '--palette', 'wong', '--bar-width', '0.65',
        '--width', '850', '--height', '395', '--na-strategy', 'error', '-o', str(root / 'gap-components.svg')
    ], check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('--evaluations', type=Path, help='Directory containing iam/ and adamw/ evaluation files')
    parser.add_argument('--size', choices=('4b', '8b'), default='4b')
    args = parser.parse_args()
    compare(args.results, args.size)
    if args.evaluations:
        scale_gains(args.results, args.evaluations, args.size)
        if args.size == '8b':
            plot_horizons(args.results)
