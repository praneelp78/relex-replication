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
    parser.add_argument('initial', type=Path, help='Native IAM checkpoint, or a basis file with --recovered-bases')
    parser.add_argument('--recovered-bases', action='store_true', help='Use the verified query_ablation.recover output')
    parser.add_argument('output', type=Path)
    parser.add_argument('--metric-run', type=Path, help='Paired IAM run supplying the metrics for an AdamW policy')
    args = parser.parse_args()
    extract(args.run, args.initial, args.output, args.metric_run, args.recovered_bases)


def extract(run, initial, output, metric_run=None, recovered=False):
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
    directories = [metric_run / 'resume/checkpoint-500']
    if not recovered:
        directories.insert(0, initial)
    for d in directories:
        step, group, state = metric(d)
        first = state[group['params'][0]]
        if not torch.equal(read(TensorStore(d), QUERY), first['master'].bfloat16()):
            raise ValueError('First optimizer matrix is not the first query')
        factors.append((step, first['factor'].double(), group['damping']))
    if [step for step, _, _ in factors] != ([497] if recovered else [33, 497]):
        raise ValueError('Unexpected IAM metric collection steps')
    if recovered:
        bases = torch.load(initial, weights_only=True, map_location='cpu')
        for cut in (25, 50):
            basis = bases[cut]
            n = delta.size(1)
            if basis.shape != (n, n * cut // 100) or basis.dtype != torch.float64:
                raise ValueError('Unexpected recovered subspace dimensions or precision')
            torch.testing.assert_close(basis.T @ basis, torch.eye(basis.size(1), dtype=basis.dtype))
    else:
        basis = eigenbasis(factors[0][1])
        bases = {cut: basis[:, :len(basis) * cut // 100] for cut in (25, 50)}
    output.mkdir(exist_ok=False)
    for fraction in (50, 25):
        low = bases[fraction]
        component = (delta @ low) @ low.T
        torch.save(component.float(), output / f'low{fraction}.pt')
        for recipient, weights in [(100, early), (500, final)]:
            applied = weights - (weights - component).bfloat16().double()
            for step, factor, damping in factors:
                print(json.dumps(dict(recipient=recipient, fraction=fraction, metric=step,
                                      **fidelity(component, applied, factor, damping))), flush=True)


if __name__ == '__main__':
    main()
