"""Plot matched on-policy rewards from two rl_stability.py checkpoint audits."""
import argparse
import csv
import json
import subprocess
from pathlib import Path
from statistics import mean


def plot(iam, adamw, output):
    runs = {name: json.loads(path.read_text()) for name, path in [('Input-Aware Muon', iam), ('AdamW', adamw)]}
    common = min(run['step'] for run in runs.values())
    if common < 5:
        raise ValueError('Need five completed updates in both runs')
    output.mkdir(exist_ok=True, parents=True)
    data = output / 'training-reward.tsv'
    with data.open('w') as file:
        writer = csv.writer(file, delimiter='\t')
        writer.writerow(['Step', 'Optimizer', 'Correct completions (%)'])
        for name, run in runs.items():
            rewards = [row['reward'] for row in run['history'][:common]]
            for end in range(5, common + 1):
                window = rewards[end - 5:end]
                if None in window:
                    raise ValueError(f'Nonfinite reward in {name} at updates {end - 4} through {end}')
                writer.writerow([end, name, 100 * mean(window)])
    cmd = ['kuva', 'line', str(data), '--x', 'Step', '--y', 'Correct completions (%)', '--color-by', 'Optimizer',
           '--legend', '--palette', 'wong', '--width', '800', '--height', '370', '--x-label', 'GRPO update',
           '--y-label', 'Correct completions (%)', '--title', 'Reward during ordinary GRPO training',
           '--subtitle', 'Qwen2.5-Math-1.5B  •  Trailing 5 updates, 256 sampled completions per update']
    subprocess.run([*cmd, '-o', str(output / 'training-reward.svg')], check=True)


def plot_accuracy(evaluations, output):
    task = '1.5b-math'
    base = json.loads((evaluations / 'shared' / task / 'base/summary.json').read_text())
    if base['questions'] != 5000:
        raise ValueError('Expected the complete shared MATH evaluation')
    data = output / 'held-out-accuracy.tsv'
    with data.open('w', newline='') as stream:
        writer = csv.writer(stream, delimiter='\t')
        writer.writerow(['Update', 'Optimizer', 'Correct', 'Evaluated', 'Accuracy (%)'])
        for arm, name in [('input-aware-muon', 'Input-Aware Muon'), ('adamw', 'AdamW')]:
            writer.writerow([0, name, base['correct'], base['questions'], 100 * base['accuracy']])
            checkpoints = (evaluations / arm / task).glob('raw-*/repairs.json')
            for path in sorted(checkpoints, key=lambda p: int(p.parent.name.split('-')[1])):
                summary = json.loads(path.with_name('summary.json').read_text())
                counts = json.loads(path.read_text())['total']
                if (counts['questions'] != 5000 or summary['questions'] != 5000 or
                        base['correct'] + counts['repairs'] - counts['regressions'] != summary['correct']):
                    raise ValueError(f'Inconsistent held-out MATH result at {path.parent}')
                step = int(path.parent.name.split('-')[1])
                writer.writerow([step, name, summary['correct'], summary['questions'],
                                 100 * summary['correct'] / summary['questions']])
    subprocess.run(['kuva', 'line', str(data), '--x', 'Update', '--y', 'Accuracy (%)', '--color-by', 'Optimizer',
                    '--legend', '--palette', 'wong', '--width', '800', '--height', '370', '--x-label', 'GRPO update',
                    '--y-label', 'Greedy accuracy (%)', '--title', 'Held-out MATH accuracy during GRPO',
                    '--subtitle', 'Qwen2.5-Math-1.5B  •  Same 5,000 questions  •  One seed, learning rate 0.000001',
                    '-o', str(output / 'held-out-accuracy.svg')], check=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--iam', type=Path, required=True)
    p.add_argument('--adamw', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--evaluations', type=Path, help='Also plot all available ordinary MATH checkpoint evaluations')
    args = p.parse_args()
    plot(args.iam, args.adamw, args.output)
    if args.evaluations:
        plot_accuracy(args.evaluations, args.output)
