"""Bind the six evaluated checkpoints to their files and compare auxiliary weights bit for bit."""
import argparse
import json
from pathlib import Path

import torch

from experiments.fp32_sweep.directions import ARMS, RADII
from relex_replication.data import sha256_file
from relex_replication.extrapolate import TensorStore


def audit(models, capture):
    parameters = capture['parameters']
    auxiliary = sorted(name for name, cfg in parameters.items() if not cfg['hidden'])
    pairs = []
    for radius in RADII:
        stores = [TensorStore(models / arm / str(radius)) for arm in ARMS]
        plain, aware = stores
        if plain.meta != aware.meta or set(plain.names) != set(parameters):
            raise ValueError(f'Checkpoint layouts disagree with capture at radius {radius}')
        for name in auxiliary:
            stop = plain.shape(name)[0] if plain.shape(name) else 1
            left, right = (store.read_block(name, 0, stop) for store in stores)
            if not torch.equal(left.reshape(-1).view(torch.uint8), right.reshape(-1).view(torch.uint8)):
                raise ValueError(f'Auxiliary weight differs at radius {radius}: {name}')
        files = {}
        for arm, store in zip(ARMS, stores, strict=True):
            files[arm] = {f.name: sha256_file(f) for f in sorted(store.root.iterdir()) if f.is_file()}
        pairs.append(dict(radius=radius, model_files=files))
    return dict(gradient_sha256=capture['gradient_sha256'], hidden_matrices=len(parameters)-len(auxiliary),
                identical_auxiliary_names=auxiliary, pairs=pairs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--capture', type=Path, required=True, help='capture.json from the observed GRPO update')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.models, json.loads(args.capture.read_text()))
    args.output.write_text(json.dumps(result, indent=2) + '\n')
