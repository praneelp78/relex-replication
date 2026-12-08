"""Measure elapsed training time and sampled output tokens in one uninterrupted GRPO interval."""
import argparse
import csv
import json
from math import isclose, isfinite
from pathlib import Path
import re


PROGRESS = re.compile(r'(\d+)/(\d+)\s+\[(\d+(?::\d+){1,2})<')


def progress_times(log, start, end, horizon):
    segments = []
    times = {}
    prior = -1
    for step, total, clock in PROGRESS.findall(log):
        step = int(step)
        if int(total) != horizon:
            continue
        if step < prior:
            segments.append(times)
            times = {}
        seconds = 0
        for field in clock.split(':'):
            seconds = seconds * 60 + int(field)
        # The first completed-update progress line precedes repeats printed around trainer logging.
        times.setdefault(step, seconds)
        prior = step
    segments.append(times)
    complete = [seg for seg in segments if all(i in seg for i in range(start, end + 1))]
    if len(complete) != 1 or any(complete[0][i] <= complete[0][i-1] for i in range(start + 1, end + 1)):
        raise ValueError('Expected exactly one uninterrupted run segment with increasing elapsed times')
    return complete[0]


def measure(log, trainer, audit, start, end, completions, horizon):
    times = progress_times(log.read_text(errors='replace'), start, end, horizon)
    state = json.loads(trainer.read_text())
    verified = json.loads(audit.read_text())
    if state['global_step'] < end or verified['step'] < end:
        raise ValueError('The selected interval is later than the verified history')
    history = {r['step']: r for r in state['log_history'] if 'step_time' in r}
    checked = {r['step']: r for r in verified['history']}
    rows = []
    for i in range(start + 1, end + 1):
        row = history[i]
        if any(checked[i][k] != row[k] for k in ('reward', 'grad_norm', 'kl', 'completions/mean_length')):
            raise ValueError(f'The native and audited training branches disagree at {i}')
        tokens = completions * row['completions/mean_length']
        correct = completions * row['reward']
        if not isclose(tokens, round(tokens), rel_tol=0.0, abs_tol=1e-6) or not isclose(correct, round(correct), rel_tol=0.0, abs_tol=1e-6):
            raise ValueError(f'Nonintegral tokens or accepted completions at {i}')
        if not isfinite(row['step_time']) or row['step_time'] <= 0:
            raise ValueError(f'Invalid trainer time at {i}')
        rows.append(dict(update=i, elapsed_seconds=times[i] - times[i-1], trainer_step_seconds=row['step_time'],
                         sampled_completions=completions, correct_completions=round(correct), generated_tokens=round(tokens)))
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('log', 'trainer', 'audit', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--steps', nargs=2, type=int, required=True, metavar=('START', 'END'))
    p.add_argument('--completions', type=int, default=256)
    p.add_argument('--horizon', type=int, default=500)
    args = p.parse_args()
    if not 0 < args.steps[0] < args.steps[1] <= args.horizon or args.completions <= 0:
        p.error('Invalid interval or generation count')
    rows = measure(args.log, args.trainer, args.audit, *args.steps, args.completions, args.horizon)
    with args.output.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
