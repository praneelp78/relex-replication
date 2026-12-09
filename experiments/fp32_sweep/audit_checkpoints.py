"""Bind the six evaluated checkpoints to their files and compare auxiliary weights bit for bit."""
import argparse
import json
from pathlib import Path

import torch

from experiments.fp32_sweep.directions import ARMS, RADII
from relex_replication.data import sha256_file
from relex_replication.extrapolate import TensorStore


def audit(models, capture, reference_models=None):
    parameters = capture['parameters']
    auxiliary = sorted(name for name, cfg in parameters.items() if not cfg['hidden'])
    pairs = []
    for radius in ((1.0,) if reference_models else RADII):
        stores = [TensorStore(models / arm / str(radius)) for arm in ARMS]
        if reference_models:
            stores.extend(TensorStore(reference_models / arm / str(radius)) for arm in ARMS)
        plain = stores[0]
        if set(plain.names) != set(parameters) or any(store.meta != plain.meta for store in stores[1:]):
            raise ValueError(f'Checkpoint layouts disagree with capture at radius {radius}')
        for name in auxiliary:
            stop = plain.shape(name)[0] if plain.shape(name) else 1
            left = plain.read_block(name, 0, stop).reshape(-1).view(torch.uint8)
            for store in stores[1:]:
                right = store.read_block(name, 0, stop).reshape(-1).view(torch.uint8)
                if not torch.equal(left, right):
                    raise ValueError(f'Auxiliary weight differs at radius {radius}: {name}')
        hashes = [{f.name: sha256_file(f) for f in sorted(store.root.iterdir()) if f.is_file()} for store in stores]
        assets = [{n: h for n, h in files.items() if not n.endswith('.safetensors')} for files in hashes]
        if any(files != assets[0] for files in assets[1:]):
            raise ValueError(f'Ancillary checkpoint files differ at radius {radius}')
        pair = dict(radius=radius, model_files=dict(zip(ARMS, hashes[:2], strict=True)))
        if reference_models:
            pair['reference_files'] = dict(zip(ARMS, hashes[2:], strict=True))
        pairs.append(pair)
    return dict(gradient_sha256=capture['gradient_sha256'], hidden_matrices=len(parameters)-len(auxiliary),
                identical_auxiliary_names=auxiliary, pairs=pairs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--reference-models', type=Path, help='Check the rounded pair against both FP32 central-radius models')
    parser.add_argument('--capture', type=Path, required=True, help='capture.json from the observed GRPO update')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.models, json.loads(args.capture.read_text()), args.reference_models)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
