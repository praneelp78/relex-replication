"""Measure how faithfully a BF16 policy can remove a fixed early input subspace."""
import argparse
import json
from pathlib import Path

import torch

from experiments.replay_early_updates import eigenbasis, mean_and_ridge, metric, read
from relex_replication.extrapolate import TensorStore

QUERY = 'model.layers.0.self_attn.q_proj.weight'


def fidelity(intended, actual, factor, damping):
    _, ridge = mean_and_ridge(factor, damping)
    desired, realized = intended @ factor, actual @ factor
    norm = (desired.square().sum() - ridge * intended.square().sum()).item()
    applied = (realized.square().sum() - ridge * actual.square().sum()).item()
    dot = ((desired * realized).sum() - ridge * (intended * actual).sum()).item()
    return dict(relative_error=(max(0, norm + applied - 2 * dot) / norm) ** .5,
                cosine=dot / (norm * applied) ** .5 if applied > 0 else None,
                applied_over_target_rms=(applied / norm) ** .5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('initial', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    run = args.run
    early = read(TensorStore(run / 'trajectory/global_step_100'), QUERY).double()
    final = read(TensorStore(run / 'trajectory/global_step_500'), QUERY).double()
    delta = early - read(TensorStore(run / 'base_model'), QUERY).double()
    factors = []
    for d in [args.initial, run / 'resume/checkpoint-500']:
        step, group, state = metric(d)
        first = state[group['params'][0]]
        if not torch.equal(read(TensorStore(d), QUERY), first['master'].bfloat16()):
            raise ValueError('First optimizer matrix is not the first query')
        factors.append((step, first['factor'].double(), group['damping']))
    basis = eigenbasis(factors[0][1])
    args.output.mkdir(exist_ok=False)
    for fraction in (50, 25):
        low = basis[:, :len(basis) * fraction // 100]
        component = (delta @ low) @ low.T
        torch.save(component.float(), args.output / f'low{fraction}.pt')
        for recipient, weights in [(100, early), (500, final)]:
            applied = weights - (weights - component).bfloat16().double()
            for step, factor, damping in factors:
                print(json.dumps(dict(recipient=recipient, fraction=fraction, metric=step,
                                      **fidelity(component, applied, factor, damping))), flush=True)


if __name__ == '__main__':
    main()
