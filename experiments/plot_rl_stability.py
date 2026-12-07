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


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--iam', type=Path, required=True)
    p.add_argument('--adamw', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    plot(args.iam, args.adamw, args.output)
