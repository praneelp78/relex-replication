"""Compute both FP32 directions from the same saved gradient, with exact metric inner products."""
import argparse
import hashlib
import json
from math import sqrt
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from relex_replication.extrapolate import TensorStore
from relex_replication.input_aware_muon import dualize, polar

ARMS = ('muon', 'input_aware_muon')
REFERENCE_RMS = 0.00659247814598717  # prior AdamW x1000 materialized hidden RMS, from 128 probes
RADII = (0.25, 1.0, 4.0)


def directions(g, L, weight, lr, decay):
    plain = polar(g) * sqrt(g.shape[0] / g.shape[1])
    aware = dualize(g, L)
    return [(d + decay * weight) * -lr for d in (plain, aware)]


def products(x, y):
    a, b = x.reshape(-1).double(), y.reshape(-1).double()
    return torch.stack((a @ a, b @ b, a @ b)).cpu()


def measures(gram, count):
    xx, yy, xy = gram.tolist()
    return {'muon_rms': sqrt(xx / count), 'input_aware_muon_rms': sqrt(yy / count),
            'cosine': xy / sqrt(xx * yy) if xx and yy else None}


@torch.no_grad()
def prepare(base_path, capture, dest, device):
    dest.mkdir(parents=True, exist_ok=True)
    info = json.loads((capture / 'capture.json').read_text())
    base = TensorStore(base_path)
    if set(info['parameters']) != set(base.names):
        raise ValueError('capture and base disagree on weight names')
    input_total, weight_total = torch.zeros((2, 3), dtype=torch.float64)
    layer_stats = []
    output_dims, elements = 0, 0
    gradient_hash = hashlib.sha256()
    for name, cfg in info['parameters'].items():
        saved = load_file(capture / f'{name}.safetensors')
        raw = saved['grad']
        gradient_hash.update(name.encode() + b'\0')
        gradient_hash.update(raw.view(torch.uint8).numpy())
        g = raw.to(device, torch.float32)
        w = base.read_block(name, 0, base.shape(name)[0]).to(device, torch.float32)
        if not torch.isfinite(g).all():
            raise FloatingPointError(name)
        if cfg['hidden']:
            L = saved['L'].to(device)
            a, b = directions(g, L, w, cfg['lr'], cfg['decay'])
            metric = products(a @ L, b @ L)
            euclidean = products(a, b)
            input_total += metric
            weight_total += euclidean
            output_dims += w.size(0)
            elements += w.numel()
            layer_stats.append({'weight': name, 'activation': measures(metric, w.size(0)),
                                'parameter': measures(euclidean, w.numel())})
            result = {ARMS[0]: a.cpu().contiguous(), ARMS[1]: b.cpu().contiguous()}
        else:
            # Bias-corrected AdamW at t=1, computed once for both arms.
            delta = -cfg['lr'] * (g / (g.abs() + info['eps']) + cfg['decay'] * w)
            result = {'shared': delta.cpu().contiguous()}
        if not all(torch.isfinite(t).all() for t in result.values()):
            raise FloatingPointError(name)
        save_file(result, dest / f'{name}.safetensors')
    if gradient_hash.hexdigest() != info['gradient_sha256']:
        raise ValueError('captured gradient fingerprint mismatch')
    summary = {'gradient_sha256': info['gradient_sha256'], 'layers': layer_stats, 'output_dims': output_dims,
               'activation': measures(input_total, output_dims), 'parameter': measures(weight_total, elements),
               'reference_rms': REFERENCE_RMS, 'radius_multiples': RADII}
    (dest / 'geometry.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print({k: v for k, v in summary.items() if k != 'layers'}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('base', 'capture', 'dest'):
        parser.add_argument('--' + key, type=Path, required=True)
    args = parser.parse_args()
    torch.set_float32_matmul_precision('highest')
    prepare(args.base, args.capture, args.dest, 'cuda')
