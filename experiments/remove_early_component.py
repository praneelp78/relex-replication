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
    parser.add_argument('--metric-run', type=Path, help='Paired IAM run supplying the metrics for an AdamW policy')
    args = parser.parse_args()
    extract(args.run, args.initial, args.output, args.metric_run)


def extract(run, initial, output, metric_run=None):
    # Both arms use the same projection, but each removes its own early change.
    base = read(TensorStore(run / 'base_model'), QUERY)
    if metric_run is not None:
        target, reference = [json.loads((root / 'run.json').read_text()) for root in (run, metric_run)]
        if (target['env'] != reference['env'] or target['config']['model'] != reference['config']['model']
                or not torch.equal(base, read(TensorStore(metric_run / 'base_model'), QUERY))):
            raise ValueError('The policy and IAM reference require the same task and base query')
    else:
        metric_run = run
    early = read(TensorStore(run / 'trajectory/global_step_100'), QUERY).double()
    final = read(TensorStore(run / 'trajectory/global_step_500'), QUERY).double()
    delta = early - base.double()
    factors = []
    for d in [initial, metric_run / 'resume/checkpoint-500']:
        step, group, state = metric(d)
        first = state[group['params'][0]]
        if not torch.equal(read(TensorStore(d), QUERY), first['master'].bfloat16()):
            raise ValueError('First optimizer matrix is not the first query')
        factors.append((step, first['factor'].double(), group['damping']))
    if [step for step, _, _ in factors] != [33, 497]:
        raise ValueError('Expected IAM metrics from updates 33 and 497')
    basis = eigenbasis(factors[0][1])
    output.mkdir(exist_ok=False)
    for fraction in (50, 25):
        low = basis[:, :len(basis) * fraction // 100]
        component = (delta @ low) @ low.T
        torch.save(component.float(), output / f'low{fraction}.pt')
        for recipient, weights in [(100, early), (500, final)]:
            applied = weights - (weights - component).bfloat16().double()
            for step, factor, damping in factors:
                print(json.dumps(dict(recipient=recipient, fraction=fraction, metric=step,
                                      **fidelity(component, applied, factor, damping))), flush=True)


if __name__ == '__main__':
    main()
