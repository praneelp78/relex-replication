"""Replay a frozen policy change on saved IAM second moments, without sampling."""
import argparse
import csv
from pathlib import Path

import torch

from relex_replication.extrapolate import TensorStore


def metric(directory):
    state = torch.load(directory / 'optimizer.pt', weights_only=True, mmap=True, map_location='cpu')
    group, = (g for g in state['param_groups'] if g['iam'])
    step, refresh = group['step_index'], group['refresh']
    if step < 1 or refresh < 1 or int(directory.name.split('-')[-1]) != step:
        raise ValueError(f'Unexpected checkpoint at {directory}')
    return 1 + (step - 1) // refresh * refresh, group, state['state']


def mean_and_ridge(factor, damping):
    # metric_factor uses the uncentered moment and a floor on its diagonal mean.
    # Assumes no additional recovery shift. Check the optimizer logs first.
    regularized = factor.square().sum().item() / len(factor)
    ridge = damping * max(1e-6, regularized / (1 + damping))
    if not 0 < ridge < regularized:
        raise ValueError('Invalid activation scale or damping')
    return regularized - ridge, ridge


def eigenbasis(factor):
    # The ridge is scalar and does not change the eigenvectors.
    eigenvalues, basis = torch.linalg.eigh(factor @ factor.T)
    if eigenvalues[0] <= 0:
        raise ValueError('Singular saved metric')
    return basis


def replay(delta, future, basis, factor, damping):
    """Project onto early eigenspaces only. Keep later cross terms in the full response."""
    mean, ridge = mean_and_ridge(factor, damping)
    n = len(basis)
    if n % 4 or factor.shape != (n, n) or delta.shape != future.shape or delta.size(1) != n:
        raise ValueError('Inconsistent input or matrix shapes')
    total = delta @ factor
    later = future @ factor
    weights = delta @ basis
    inputs = basis.T @ factor

    def record(label, width, movement, output):
        weight_sq = movement.square().sum().item()
        energy = output.square().sum().item() - ridge * weight_sq
        future_sq = later.square().sum().item() - ridge * future.square().sum().item()
        overlap = (output * later).sum().item() - ridge * (movement * future).sum().item()
        residual = total - output
        other_sq = residual.square().sum().item() - ridge * (delta - movement).square().sum().item()
        return dict(band=label, width=width, mean_input_sq=mean, ridge=ridge,
                    input_trace=inputs[:width].square().sum().item() - width * ridge,
                    weight_sq=weight_sq, response_sq=energy, complement_sq=other_sq,
                    future_sq=future_sq, future_dot=overlap)

    yield record('all', n, delta, total)
    for label, k in [('bottom25', n // 4), ('bottom50', n // 2)]:
        yield record(label, k, weights[:, :k] @ basis[:, :k].T, weights[:, :k] @ inputs[:k])


def read(store, name):
    weight = store.read_block(name, 0, store.shape(name)[0])
    if weight.dtype != torch.bfloat16:
        raise ValueError(f'Expected BF16 policy for {name}')
    return weight


def run(args):
    from transformers import AutoConfig, AutoModelForCausalLM

    base = TensorStore(args.base)
    arms = {tag: (TensorStore(early), TensorStore(late)) for tag, early, late in args.arm}
    metrics = [metric(d) for d in args.metrics]
    steps = [s for s, _, _ in metrics]
    with torch.device('meta'):
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(args.base, local_files_only=True))
    names = [n + '.weight' for n, mod in model.named_modules()
             if isinstance(mod, torch.nn.Linear) and mod is not model.get_output_embeddings()]
    if len(arms) != len(args.arm) or steps != sorted(set(steps)) or set(args.names) - set(names):
        raise ValueError('Check arm labels, metric order and requested matrices')
    ids = dict(zip(names, metrics[0][1]['params'], strict=True))
    if any(g['params'] != metrics[0][1]['params'] for _, g, _ in metrics):
        raise ValueError('Inconsistent optimizer mapping')
    checks = [TensorStore(d) for d in args.metrics]
    for name in args.names:
        pid = ids[name]
        original = read(base, name).double()
        factors = []
        for (_, group, state), store in zip(metrics, checks, strict=True):
            factor = state[pid]['factor']
            if factor.shape != (original.size(1),) * 2 or not torch.equal(
                    state[pid]['master'].bfloat16(), read(store, name)):
                raise ValueError(f'Optimizer mapping disagrees with policy for {name}')
            factors.append(factor.double())
        basis = eigenbasis(factors[0])
        for tag, (early, late) in arms.items():
            before = read(early, name).double()
            delta, future = before - original, read(late, name).double() - before
            for (step, group, _), factor in zip(metrics, factors, strict=True):
                for row in replay(delta, future, basis, factor, group['damping']):
                    yield dict(arm=tag, matrix=name, metric=step, **row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--arm', nargs=3, metavar=('LABEL', 'EARLY', 'FINAL'), action='append', required=True)
    parser.add_argument('--metrics', type=Path, nargs='+', required=True)
    parser.add_argument('--names', nargs='+', required=True)
    args = parser.parse_args()
    with args.output.open('x') as handle:
        for i, row in enumerate(run(args)):
            if not i:
                writer = csv.DictWriter(handle, fieldnames=row, delimiter='\t', lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            handle.flush()
            if row['band'] == 'bottom50':
                print(row['arm'], row['matrix'], row['metric'], row['response_sq'], flush=True)


if __name__ == '__main__':
    main()
