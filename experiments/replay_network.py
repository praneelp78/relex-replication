"""Compare early changes across all hidden matrices using paired output probes."""
import argparse
from pathlib import Path
import csv
import time

import torch

from experiments.replay_early_updates import mean_and_ridge, metric, read
from relex_replication.extrapolate import TensorStore


def low_filter(vectors, initial, ridge):
    # Eigenvalue multiplier r/(s+r) for initial input variance s and fixed ridge r.
    return ridge * torch.cholesky_solve(vectors, initial)


def measure(vectors, factor, ridge):
    # V = D.T @ Z, where each column of Z is a standard normal output probe.
    # Subtract the ridge on each probe individually, before averaging.
    raw = vectors.double().square().sum(0)
    response = (factor.T @ vectors).double().square().sum(0) - ridge * raw
    return raw, response


def run(args):
    from transformers import AutoConfig, AutoModelForCausalLM

    base = TensorStore(args.base)
    arms = {arm: TensorStore(folder) for arm, folder in args.arm}
    with torch.device('meta'):
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(args.base, local_files_only=True))
    names = [n + '.weight' for n, mod in model.named_modules()
             if isinstance(mod, torch.nn.Linear) and mod is not model.get_output_embeddings()]
    snapshots = [metric(folder) for folder in args.metrics]
    steps = [s for s, _, _ in snapshots]
    ids = snapshots[0][1]['params']
    if (len(arms) != len(args.arm) or steps != sorted(set(steps)) or
            any(g['params'] != ids for _, g, _ in snapshots) or args.probes < 2 or args.probes % 2):
        raise ValueError('Check arm labels, metric mapping, step order and even probe count')
    rng = torch.Generator().manual_seed(1)
    start = time.monotonic()
    for i, (name, pid) in enumerate(zip(names, ids, strict=True), 1):
        original = read(base, name).float()
        m, n = original.shape
        z = torch.randn(m, args.probes, generator=rng)
        # Use identical probes for both arms and every time point.
        vectors = torch.cat([(read(arm, name).float() - original).T @ z for arm in arms.values()], dim=1)
        for j, (step, group, state) in enumerate(snapshots):
            factor = state[pid]['factor']
            if factor.shape != (n, n) or factor.dtype != torch.float32 or state[pid]['master'].shape != (m, n):
                raise ValueError(f'Optimizer mapping disagrees at {name}')
            mean, ridge = mean_and_ridge(factor, group['damping'])
            if j == 0:
                low = low_filter(vectors, factor, ridge)
                combined = torch.cat((vectors, low), dim=1)
            weight, response = measure(combined, factor, ridge)
            labels = [(arm, band, half) for band in ('all', 'low') for arm in arms for half in (1, 2)]
            for label, w, r in zip(labels, weight.chunk(len(labels)), response.chunk(len(labels)), strict=True):
                arm, band, half = label
                if not torch.isfinite(r).all():
                    raise ValueError(f'Invalid response at {name}, step {step}')
                yield dict(matrix=name, arm=arm, metric=step, band=band, half=half, outputs=m,
                           mean_input_sq=mean, weight_sq=w.mean().item(), response_sq=r.mean().item())
        if i == 1 or i % 14 == 0 or i == len(names):
            print(i, name, round(time.monotonic() - start, 1), 'seconds', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--arm', nargs=2, metavar=('LABEL', 'EARLY'), action='append', required=True)
    parser.add_argument('--metrics', nargs='+', type=Path, required=True)
    parser.add_argument('--probes', type=int, default=128)
    args = parser.parse_args()
    with args.output.open('x') as handle:
        for index, row in enumerate(run(args)):
            if not index:
                writer = csv.DictWriter(handle, fieldnames=row, delimiter='\t', lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            if index % 100 == 0:
                handle.flush()
