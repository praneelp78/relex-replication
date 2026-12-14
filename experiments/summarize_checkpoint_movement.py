"""Compare equal-length checkpoint intervals in weight space and on fixed layer inputs."""
import argparse
import json
from pathlib import Path

import numpy as np

from experiments.knights_knaves_outcomes import write_table


def equal_blocks(steps, gram, width):
    """Pool adjacent displacements by summation, including all cross terms."""
    edges = list(range(0, steps[-1] + 1, width))
    if steps != sorted(set(steps)) or steps[0] != 0 or edges[-1] != steps[-1]:
        raise ValueError('Expected increasing steps spanning whole intervals')
    bounds = [steps.index(t) for t in edges]
    combine = np.zeros((len(edges) - 1, len(steps) - 1))
    for i, (start, stop) in enumerate(zip(bounds, bounds[1:])):
        combine[i, start:stop] = 1
    return combine @ gram @ combine.T


def alignment(gram, start, end, current):
    """Cosine of the sum over [start, end) with one interval."""
    denom = gram[start:end, start:end].sum() * gram[current, current]
    if denom <= 0:
        return None
    return gram[start:end, current].sum() / np.sqrt(denom)


def summarize(weights, responses, audit, width=100):
    steps = weights['steps']
    tensors = weights['tensors']
    hidden = responses['tensors']
    if responses['steps'] != steps or not hidden or not hidden.keys() <= tensors.keys():
        raise ValueError('Mismatched snapshots or hidden count')
    if audit['optimizer_tensor_counts'].get('factor', len(hidden)) != len(hidden):
        raise ValueError('Unexpected IAM factor count')
    if sum(t['elements'] for t in tensors.values()) != audit['model_elements'] or any(
            t['elements'] != tensors[name]['elements'] for name, t in hidden.items()):
        raise ValueError('Mismatched model or hidden shapes')
    if sum(t['changed'] for t in tensors.values()) != audit['changed_model_elements']:
        raise ValueError('Final policy disagrees with the independent count of changed parameters')
    full = np.sum([t['gram'] for t in tensors.values()], axis=0)
    net = np.sqrt(full[1:, 1:].sum() / full[0, 0])
    if not np.isclose(net, audit['relative_weight_displacement'], rtol=1e-6, atol=0):
        raise ValueError('Final model displacement disagrees with the independent checkpoint audit')
    full = equal_blocks(steps, full[1:, 1:], width)
    raw = np.array([tensors[name]['gram'] for name in hidden])[:, 1:, 1:]
    layers = equal_blocks(steps, raw, width)
    layer_total = layers.sum(axis=0)
    responses_by_half = np.array([t['grams'] for t in hidden.values()])
    normalizer = responses['probes'] * sum(t['outputs'] for t in hidden.values())
    projected = equal_blocks(steps, responses_by_half, width) / normalizer
    half = projected.sum(axis=0) * 2
    response_total = half.mean(axis=0)
    first = [n in ('model.layers.0.mlp.up_proj.weight', 'model.layers.0.mlp.gate_proj.weight') for n in hidden]
    if sum(first) != 2:
        raise ValueError('Missing first MLP matrix')
    rows = []
    for i in range(len(full)):
        squared = layers[:, i, i]
        row = dict(start=i * width, end=(i + 1) * width,
                   all_weight_norm=np.sqrt(full[i, i]),
                   hidden_weight_norm=np.sqrt(layer_total[i, i]),
                   first_gate_up_pct=100 * squared[first].sum() / squared.sum(),
                   top_matrix=list(hidden)[squared.argmax()],
                   top_matrix_pct=100 * squared.max() / squared.sum(),
                   top_matrix_output_pct=100 * projected[squared.argmax(), :, i, i].sum() / response_total[i, i],
                   metric_update=responses['metric_update'],
                   output_rms=np.sqrt(response_total[i, i]),
                   first_half_rms=np.sqrt(half[0, i, i]), second_half_rms=np.sqrt(half[1, i, i]))
        for key, g in [('hidden', layer_total), ('output', response_total)]:
            row[key + '_vs_prior'] = alignment(g, 0, i, i)
            row[key + '_vs_previous'] = alignment(g, max(0, i - 1), i, i)
            row[key + '_vs_first'] = alignment(g, 0, 1, i) if i else None
            row[key + '_vs_prior_with_gap'] = alignment(g, 0, max(0, i - 1), i)
        row['probes'] = responses['probes']
        rows.append(row)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('weights', 'responses', 'audit', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    inputs = [json.loads(p.read_text()) for p in (args.weights, args.responses, args.audit)]
    write_table(args.output, summarize(*inputs))
