"""Compare Qwen3-8B RELEX projections with continued GRPO and the fitted endpoint."""
import argparse
import csv
from pathlib import Path
import subprocess

from experiments.evaluate_grid import variants
from experiments.knights_knaves_grid import paired_counts
from experiments.knights_knaves_outcomes import write_table
from experiments.paired_results import records
from relex_replication._vendor.logic_rl import kk
from relex_replication.data import sha256_file
from relex_replication.envs import KK_PREFIX, quietly


def contrast(projected, actual):
    if projected.keys() != actual.keys() or not projected:
        raise ValueError('Mismatched puzzles')
    paired = paired_counts(projected, actual)
    common = [k for k in projected if all(s[k]['reward'] in (-.5, 3.) for s in (projected, actual))]
    delta = sum(int(projected[k]['correct']) - int(actual[k]['correct']) for k in common)
    return dict(**paired, both_scorable=len(common), net_both_scorable=delta,
                net_one_scorable=paired['repairs'] - paired['regressions'] - delta)


def report(evaluations, output):
    with (output / 'full-grid.tsv').open() as f:
        grid = {r['setting']: r for r in csv.DictReader(f, delimiter='\t')}
    strict, scores = [], {}
    for name, _, _ in variants('8b', 'kk'):
        paths = [evaluations / name / f'{field}.jsonl' for field in ('scores', 'generations')]
        if any(sha256_file(path) != grid[name][f'{path.stem}_sha256'] for path in paths):
            raise ValueError(f'Regrade the grid before comparing {name}')
        scores[name], generations = map(records, paths)
        count = 0
        for row in generations.values():
            _, processed = quietly(kk.extract_solution, KK_PREFIX + row['response'])
            count += int(quietly(kk.validate_response_structure, processed))
        strict.append(dict(setting=name, responses=len(generations), strict_valid=count))
    write_table(output / 'grid-format.tsv', strict)

    def compare(name, reference, **columns):
        return dict(**columns, RELEX=int(grid[name]['correct']), GRPO=int(grid[reference]['correct']),
                    **contrast(scores[name], scores[reference]))

    horizons = [compare(name, name.replace('horizon-', 'raw-'), Target=int(name.split('-')[1]))
                for name in scores if name.startswith('horizon-')]
    scales = [compare(name, 'raw-55', Scale=float(name.split('-')[1]))
              for name in scores if name.startswith('scale-')]
    scales.append(compare('horizon-500', 'raw-55', Scale=1.0))
    for stem, rows, axis, title, label in [
        ('horizons', horizons, 'Target', 'Projecting 55 updates versus continuing training', 'Target GRPO update'),
        ('scales', scales, 'Scale', 'Scaling the projection to update 500', 'Multiplier on the projected displacement'),
    ]:
        table = output / f'{stem}.tsv'
        write_table(table, sorted(rows, key=lambda r: r[axis]))
        reference = 'matched target' if stem == 'horizons' else 'update 55'
        subprocess.run([
            'kuva', 'line', str(table), '--x', axis, '--y', 'GRPO,RELEX', '--legend',
            '--title', title, '--subtitle', f'8B Knights and Knaves   /   GRPO reference at {reference}',
            '--x-label', label, '--y-label', 'Solved out of 498', '--stroke-width', '3',
            '--y-min', '0', '--y-max', '350' if stem == 'horizons' else '180',
            '--width', '850', '--height', '405', '--palette', 'wong', '--na-strategy', 'error',
            '-o', str(output / f'{stem}.svg'),
        ], check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evaluations', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    report(args.evaluations, args.output)
