"""Recover the matched early query subspaces from the actual IAM intervention tensors."""
import argparse
import json
from pathlib import Path

import torch

from experiments.replay_early_updates import read
from experiments.remove_early_component import QUERY
from relex_replication.extrapolate import TensorStore


def recover_basis(delta, component, k):
    # If C = D P has rank k = rank(P), its row space is precisely range(P).
    # Never fill unobserved directions when the retained update is rank deficient.
    if delta.shape != component.shape or not 0 < k < component.size(1):
        raise ValueError('Check component shape and requested rank')
    values, vectors = torch.linalg.eigh(component.T @ component)
    large = values[-k].item()
    small = max(0., values[-k - 1].item())
    if large <= 1e-10 * values[-1].item() or small > 1e-8 * large:
        raise ValueError('Cannot identify the requested subspace from the saved component')
    basis = vectors[:, -k:].contiguous()
    error = ((delta @ basis) @ basis.T - component).norm() / component.norm()
    if not error < 1e-6:
        raise ValueError('Saved component disagrees with the IAM policy change')
    return basis, dict(rank=k, smallest_retained=large, largest_discarded=small, relative_error=error.item())


def recover(base, early, components, output):
    delta = read(TensorStore(early), QUERY).double() - read(TensorStore(base), QUERY).double()
    bases, report = {}, {}
    for cut in (25, 50):
        saved = torch.load(components / f'low{cut}.pt', weights_only=True, map_location='cpu')
        bases[cut], report[cut] = recover_basis(delta, saved.double(), delta.size(1) * cut // 100)
    overlap = (bases[25].T @ bases[50]).square().sum().item() / bases[25].size(1)
    if abs(1 - overlap) > 1e-8:
        raise ValueError('Recovered quarter is not nested in the half')
    report['nested_overlap'] = overlap
    with output.open('xb') as f:
        torch.save(bases, f)
    print(json.dumps(report, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'early', 'components', 'output'):
        parser.add_argument(name, type=Path)
    recover(**vars(parser.parse_args()))
