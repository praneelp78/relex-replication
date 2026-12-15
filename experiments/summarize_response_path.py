"""Split the net response of early policy updates into step size and alignment."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


def cosine(gram, u, v):
    a, b = u @ gram @ u, v @ gram @ v
    return float(u @ gram @ v) / math.sqrt(a * b) if a > 0 and b > 0 else None


def checked(rows):
    previous, metadata = {}, None
    for t, row in enumerate(rows, 1):
        steps = sorted({1, *range(max(1, t - 2), t + 1)})
        recipe = {k: row[k] for k in ('arms', 'probes', 'seed', 'metric', 'outputs', 'matrices')}
        if metadata is None:
            metadata = recipe
        if recipe != metadata or row['steps'] != steps or tuple(row['arms']) != ('iam', 'adamw'):
            raise ValueError(f'Inconsistent or missing measurements at step {t}')
        g = np.asarray(row['grams'], dtype=np.float64)
        if g.shape != (2, 2*len(steps), 2*len(steps)) or not np.isfinite(g).all():
            raise ValueError(f'Invalid paired products at step {t}')
        if not np.allclose(g, g.transpose(0, 2, 1), atol=0) or np.linalg.eigvalsh(g).min() < -1e-10 * abs(g).max():
            raise ValueError(f'Invalid Gram matrix at step {t}')
        keep = {}
        for i, a in enumerate(steps):
            for j, b in enumerate(steps):
                block = g[:, 2*i:2*i+2, 2*j:2*j+2]
                if (a, b) in previous and not np.allclose(previous[a, b], block, rtol=1e-7, atol=1e-19):
                    raise ValueError(f'Probes changed at step {t}')
                keep[a, b] = block
        previous = keep
        yield t, steps, g


def summarize(rows):
    # For each arm keep sums of squared steps, adjacent cross terms and all other cross terms.
    totals = np.zeros((3, 2, 2, 3))
    for t, steps, halves in checked(rows):
        eye = np.eye(2 * len(steps))
        positions = {s: eye[2*i:2*i+2] for i, s in enumerate(steps)}
        positions[0] = np.zeros_like(eye[:2])
        update = positions[t] - positions[t-1]
        for half, gram in enumerate((halves.mean(0), *halves)):
            for start in range(min(t, 2)):
                net = positions[t] - positions[start]
                prior = positions[t-1] - positions[start]
                gap = positions[max(start, t-2)] - positions[start]
                previous = prior - gap
                out = dict(start=start, step=t, half=half, net_cosine=cosine(gram, *net),
                           update_cosine=cosine(gram, *update))
                for i, name in enumerate(('iam', 'adamw')):
                    change = update[i]
                    step_sq = change @ gram @ change
                    net_sq = net[i] @ gram @ net[i]
                    totals[half, start, i] += (step_sq, 2 * change @ gram @ previous[i], 2 * change @ gram @ gap[i])
                    sum_sq, adjacent, separated = totals[half, start, i]
                    if sum_sq <= 0 or abs(sum_sq + adjacent + separated - net_sq) > 1e-8 * sum_sq:
                        raise ValueError(f'Path energy mismatch for {name} at {t}')
                    out.update({
                        f'{name}_net_rms': math.sqrt(net_sq),
                        f'{name}_update_rms': math.sqrt(step_sq),
                        f'{name}_rms_step_size': math.sqrt(sum_sq / (t - start)),
                        f'{name}_net_over_quadrature': math.sqrt(net_sq / sum_sq),
                        f'{name}_adjacent_over_sum_sq': adjacent / sum_sq,
                        f'{name}_separated_over_sum_sq': separated / sum_sq,
                        f'{name}_prior_cosine': cosine(gram, change, prior[i]),
                        f'{name}_previous_cosine': cosine(gram, change, previous[i]),
                        f'{name}_gap_cosine': cosine(gram, change, gap[i]),
                    })
                yield out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, nargs='+', help='Ordered JSONL segments from early_response_path')
    parser.add_argument('output', type=Path)
    parser.add_argument('--end', type=int, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for path in args.input for line in path.read_text().splitlines()]
    if len(rows) != args.end or args.end < 1:
        parser.error('Unexpected number of updates')
    results = list(summarize(rows))
    with args.output.open('x') as f:
        writer = csv.DictWriter(f, fieldnames=results[0], delimiter='\t', lineterminator='\n')
        writer.writeheader()
        # Early steps have no prior displacement to compare with.
        writer.writerows({k: 'NA' if v is None else v for k, v in row.items()} for row in results)
