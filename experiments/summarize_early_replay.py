"""Pool the fixed-update replay by output coordinates, preserving paired probe halves."""
import argparse
import csv
import subprocess
from collections import defaultdict
from math import sqrt
from pathlib import Path


def summarize(rows, expected, metrics, arms, omit=()):
    keys = set()
    by_cell = defaultdict(list)
    for row in rows:
        matrix = row['matrix']
        cell = row['arm'], int(row['metric']), row['band'], int(row['half'])
        if (matrix, cell) in keys:
            raise ValueError(f'Duplicate observation for {matrix}, {cell}')
        keys.add((matrix, cell))
        if matrix not in omit:
            by_cell[cell].append(row)

    if len(by_cell) != len(arms) * len(metrics) * 4:
        raise ValueError('Unexpected cell count')
    for arm in arms:
        for half in (0, 1, 2):
            for step in metrics:
                def pool(band):
                    selected = [row for h in ([half] if half else [1, 2])
                                for row in by_cell[arm, step, band, h]]
                    if len(selected) != (1 if half else 2) * (expected - len(omit)):
                        raise ValueError(f'Incomplete cell for {arm}, {step}, {band}, {half}')
                    return (sum(int(r['outputs']) for r in selected),
                            sum(float(r['weight_sq']) for r in selected),
                            sum(float(r['response_sq']) for r in selected))

                size, weight, energy = pool('all')
                _, low_weight, low_energy = pool('low')
                full, filtered = sqrt(energy / size), sqrt(low_energy / size)
                if step == metrics[0]:
                    start, start_low = full, filtered
                yield dict(arm=arm, half=half, metric=step, matrices=expected - len(omit),
                           rms=full, filtered_rms=filtered, rms_ratio=full / start,
                           filtered_ratio=filtered / start_low, weight_percent=100 * low_weight / weight,
                           energy_percent=100 * low_energy / energy)


def report(folder):
    for task, count, metrics, arms in [('kk', 252, (33, 497), ('iam',)),
                                       ('math', 196, (1, 81, 193, 337, 401, 497), ('iam', 'adamw', 'iam1', 'adamw1'))]:
        with (folder / f'{task}-network.tsv').open() as f:
            rows = list(csv.DictReader(f, delimiter='\t'))
        # One matrix has a non-PSD reconstructed second moment after removing the ridge.
        # Use one fixed exclusion at all steps for both optimizers. Retain the unedited
        # signed pooled sensitivity calculation alongside the main estimate.
        invalid = {r['matrix'] for r in rows if float(r['response_sq']) < 0}
        if invalid != ({'model.layers.2.mlp.down_proj.weight'} if task == 'math' else set()):
            raise ValueError(f'Unexpected negative estimates: {invalid}')
        for omit in ([invalid, set()] if invalid else [set()]):
            for row in summarize(rows, count, metrics, arms, omit):
                yield dict(task=task, **row)


def chart(folder, results):
    observed = {(r['arm'], r['metric']): r['filtered_rms'] * 1e7 for r in results
                if r['task'] == 'math' and r['matrices'] == 195 and r['half'] == 0}
    source = folder / 'response.tsv'
    with source.open('w') as f:
        writer = csv.writer(f, delimiter='\t', lineterminator='\n')
        writer.writerow(('Update', 'IAM', 'AdamW'))
        for step in sorted({s for _, s in observed}):
            writer.writerow((step, observed['iam', step], observed['adamw', step]))
    subprocess.run([
        'kuva', 'line', str(source), '--x', 'Update', '--y', 'IAM,AdamW', '--legend',
        '--title', 'How strongly do later inputs activate early updates?',
        '--subtitle', '1.5B MATH  /  First 100 updates held fixed  /  195 hidden matrices',
        '--x-label', 'Training step when IAM collected the inputs',
        '--y-label', 'Low-variance output RMS (10⁻⁷)',
        '--width', '840', '--height', '405', '--stroke-width', '3', '--palette', 'tol-bright',
        '--y-min', '0', '--x-min', '0', '--x-max', '500', '--x-tick-step', '100',
        '--na-strategy', 'error', '-o', str(folder / 'response.svg')
    ], check=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--plot', action='store_true')
    args = p.parse_args()
    folder = args.folder
    results = list(report(folder))
    with (folder / 'summary.tsv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=results[0], delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(results)
    if args.plot:
        chart(folder, results)
