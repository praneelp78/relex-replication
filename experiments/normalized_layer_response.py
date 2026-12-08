"""Compare a GRPO displacement with an isotropic direction of the same size in each matrix."""
import argparse
import csv
import json
import math
from pathlib import Path

import torch

from relex_replication.extrapolate import TensorStore


def squared_norm(matrix):
    return sum(chunk.double().square().sum().item() for chunk in matrix.split(128))


def measure(checkpoint, probes, iam, adamw, iam_norms, adamw_norms, exact_outputs):
    metric = json.loads(probes.read_text())
    state = torch.load(checkpoint / 'optimizer.pt', mmap=True, weights_only=True, map_location='cpu')
    group, = (g for g in state['param_groups'] if g['iam'])
    step = group['step_index']
    collected = 1 + (step - 1) // group['refresh'] * group['refresh']
    if (step, collected) != (metric['metric_checkpoint_step'], metric['metric_collection_step']):
        raise ValueError('Probe metric and saved checkpoint disagree')
    start = metric['start_step']
    arms = {}
    for tag, run, norms in [('iam', iam, iam_norms), ('adamw', adamw, adamw_norms)]:
        recorded = json.loads(norms.read_text())
        if start != recorded['start_step'] or recorded['end_step'] <= start:
            raise ValueError('Inconsistent comparison interval')
        stores = [TensorStore(run / f'trajectory/global_step_{s}') for s in (start, recorded['end_step'])]
        arms[tag] = (recorded, *stores)
    if arms['iam'][0]['end_step'] != arms['adamw'][0]['end_step']:
        raise ValueError('Arm endpoints differ')
    # The probe JSON records the original model registration order verified by first_step_metric.py.
    responses = metric['layers']
    if len({r['weight'] for r in responses}) != len(responses) or not exact_outputs <= {r['weight'] for r in responses}:
        raise ValueError('Duplicate or missing matrices')
    for recorded, _, _ in arms.values():
        if [r['weight'] for r in recorded['layers']] != [r['weight'] for r in responses]:
            raise ValueError('Weight and response tables refer to different matrices')
    for i, (row, pid) in enumerate(zip(responses, group['params'], strict=True)):
        name = row['weight']
        saved = state['state'][pid]
        factor = saved['factor']
        m, n = saved['master'].shape
        if factor.shape != (n, n):
            raise ValueError(f'Invalid input factor for {name}')
        mean_square = squared_norm(factor) / n
        for tag, (recorded, before, after) in arms.items():
            if before.shape(name) != (m, n) or before.meta[name] != after.meta[name]:
                raise ValueError(f'Weight mapping differs for {name}')
            weight_energy = recorded['layers'][i]['later_frobenius_norm'] ** 2
            sampled = m * row[f'{tag}_output_rms'] ** 2
            exact = None
            if name in exact_outputs:
                delta = after.read_block(name, 0, m).double() - before.read_block(name, 0, m).double()
                if not math.isclose(squared_norm(delta), weight_energy, rel_tol=1e-8):
                    raise ValueError(f'Checkpoint displacement differs for {tag} {name}')
                exact = squared_norm(delta @ factor.double())
            isotropic = weight_energy * mean_square
            if not all(math.isfinite(v) and v > 0 for v in (mean_square, isotropic)):
                raise ValueError(f'Invalid scale for {tag} {name}')
            yield dict(metric_update=collected, start_update=start, end_update=recorded['end_step'],
                       weight=name, optimizer=tag, output_width=m, input_width=n,
                       regularized_mean_input_square=mean_square, weight_squared_norm=weight_energy,
                       isotropic_output_energy=isotropic, sampled_output_energy=sampled,
                       exact_output_energy=exact, response_to_isotropic_energy=(sampled if exact is None else exact) / isotropic)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ('checkpoint', 'probes', 'iam', 'adamw', 'iam-norms', 'adamw-norms', 'output'):
        p.add_argument('--' + flag, type=Path, required=True)
    p.add_argument('--exact-output', action='append', default=[], help='weight name for an exact FP64 output norm')
    args = p.parse_args()
    rows = list(measure(args.checkpoint, args.probes, args.iam, args.adamw, args.iam_norms, args.adamw_norms,
                        set(args.exact_output)))
    with args.output.open('w', newline='') as stream:
        table = csv.DictWriter(stream, fieldnames=rows[0], delimiter='\t', lineterminator='\n')
        table.writeheader()
        table.writerows(rows)
