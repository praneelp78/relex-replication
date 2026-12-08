"""Compare saved FP32 master and BF16 policy paths on exactly the same IAM checkpoints."""
import argparse
import csv
import json
from pathlib import Path

import torch

from relex_replication.extrapolate import TensorStore


# Four vectors: earlier and later movement of the master, then of the policy.
PRODUCTS = {
    'master_prior_sq': (0, 0), 'master_interval_sq': (1, 1), 'master_prior_interval_dot': (0, 1),
    'policy_prior_sq': (2, 2), 'policy_interval_sq': (3, 3), 'policy_prior_interval_dot': (2, 3),
    'interval_master_policy_dot': (1, 3), 'master_prior_policy_interval_dot': (0, 3),
    'policy_prior_master_interval_dot': (2, 1),
}
BOUNDARY_PRODUCTS = ('master_boundary_interval_sq', 'master_boundary_prior_interval_dot')


def load_state(directory):
    saved = torch.load(directory / 'optimizer.pt', mmap=True, weights_only=True, map_location='cpu')
    group, = (g for g in saved['param_groups'] if g['iam'])
    step = group['step_index']
    if step < 1 or directory.name != f'checkpoint-{step}':
        raise ValueError(f'Native step mismatch at {directory}')
    return step, group, saved['state']


def products(vectors):
    values = [(vectors[i] * vectors[j]).sum() for i, j in PRODUCTS.values()]
    # Keep both outer policy checkpoints fixed. Use the unrounded middle checkpoint
    # in both adjacent differences. This also applies after a common linear projection.
    master_prior, _, policy_prior, policy_interval = vectors
    mixed_interval = policy_interval + (policy_prior - master_prior)
    values.extend([mixed_interval.square().sum(), (master_prior * mixed_interval).sum()])
    return torch.stack(values)


def measure(base_path, start, end, metric, names, probes, seed):
    base, old, new = map(TensorStore, (base_path, start, end))
    lo, first, before = load_state(start)
    hi, last, after = load_state(end)
    ms, fitted, factors = load_state(metric)
    refresh = fitted['refresh']
    if hi <= lo or refresh < 1 or first['params'] != last['params'] or first['params'] != fitted['params']:
        raise ValueError('Incompatible native optimizer groups or time interval')
    if base.names != old.names or base.names != new.names or not names or len(set(names)) != len(names):
        raise ValueError('Inconsistent checkpoints or repeated matrix names')
    collected = 1 + (ms - 1) // refresh * refresh
    rng = torch.Generator().manual_seed(seed)
    for name, pid in zip(names, first['params'], strict=True):
        m, n = base.shape(name)
        masters = [state[pid]['master'] for state in (before, after)]
        factor = factors[pid]['factor']
        if (old.meta[name] != new.meta[name] or old.meta[name] != base.meta[name] or factor.shape != (n, n) or
                any(w.shape != (m, n) or w.dtype != torch.float32 for w in masters)):
            raise ValueError(f'Matrix mapping or dtype differs at {name}')
        inputs = factor @ torch.randn(n, probes, generator=rng)
        fields = (*PRODUCTS, *BOUNDARY_PRODUCTS)
        raw = torch.zeros(len(fields), dtype=torch.float64)
        projected = torch.zeros_like(raw)
        master_changed = policy_changed = 0
        for lo_row in range(0, m, 256):
            hi_row = min(lo_row + 256, m)
            b0 = base.read_block(name, lo_row, hi_row)
            bs, be = [store.read_block(name, lo_row, hi_row) for store in (old, new)]
            ws, we = [w[lo_row:hi_row] for w in masters]
            if (b0.dtype != torch.bfloat16 or bs.dtype != torch.bfloat16 or
                    not torch.equal(ws.bfloat16(), bs) or not torch.equal(we.bfloat16(), be)):
                raise ValueError(f'Serialized BF16 policy disagrees with rounded master at {name}')
            master_changed += torch.count_nonzero(we != ws).item()
            policy_changed += torch.count_nonzero(be != bs).item()
            raw_vectors = [ws.double() - b0, we.double() - ws, bs.double() - b0, be.double() - bs]
            raw += products(raw_vectors)
            responses = [(v.float() @ inputs).double() for v in raw_vectors]
            projected += products(responses) / probes
        for geometry, values in [('weights', raw), ('layer_outputs', projected)]:
            if not torch.isfinite(values).all():
                raise ValueError(f'Nonfinite {geometry} products for {name}')
            yield dict(start_checkpoint=lo, end_checkpoint=hi, metric_update=collected, probes=probes, seed=seed,
                       weight=name, elements=m * n, master_changed=master_changed, policy_changed=policy_changed,
                       geometry=geometry, **dict(zip(fields, values.tolist(), strict=True)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'start', 'end', 'metric', 'layers-from', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--probes', type=int, default=128)
    p.add_argument('--seed', type=int, default=1)
    args = p.parse_args()
    if args.probes < 1:
        p.error('probes must be positive')
    names = [row['weight'] for row in json.loads(args.layers_from.read_text())['layers']]
    rows = list(measure(args.base, args.start, args.end, args.metric, names, args.probes, args.seed))
    with args.output.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
