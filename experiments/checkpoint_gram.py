"""Gram matrices of policy displacements across saved BF16 checkpoints, per tensor."""
import argparse
import json
import math
from pathlib import Path
import time

import torch

from relex_replication.extrapolate import TensorStore, blocks


def measure(stores, name):
    # Rows are the base followed by consecutive checkpoint differences.
    gram = torch.zeros(len(stores), len(stores), dtype=torch.float64)
    changed = 0
    for lo, hi, _, _ in blocks(stores[0].shape(name)):
        weights = torch.stack([s.read_block(name, lo, hi).flatten() for s in stores])
        changed += (weights[0] != weights[-1]).sum().item()
        w = weights.double()
        vectors = torch.cat([w[:1], w[1:] - w[:-1]])
        gram.addmm_(vectors, vectors.T)
    if not torch.isfinite(gram).all():
        raise ValueError(f'Nonfinite weight at {name}')
    return dict(elements=math.prod(stores[0].shape(name)), changed=changed, gram=gram.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('evals', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--steps', type=int, nargs='+', default=[55, 100, 200, 300, 400, 500])
    args = parser.parse_args()
    steps = [0, *args.steps]
    if sorted(set(steps)) != steps or args.output.exists():
        raise ValueError('Expected increasing positive steps and a new output path')
    stores, hashes, stamps = [], {}, {}
    for step in steps:
        root = args.run / (f'trajectory/global_step_{step}' if step else 'base_model')
        label = f'raw-{step}' if step else 'base'
        model = json.loads((args.evals / label / 'evaluation.json').read_text())['model']
        if Path(model['path']) != root:
            raise ValueError(f'Unexpected model path at {label}')
        store = TensorStore(root)
        files = set(store.files.values())
        if {f.name for f in files} != {f for f in model['files'] if f.endswith('.safetensors')}:
            raise ValueError(f'Unexpected shards at {label}')
        hashes[label] = {f.name: model['files'][f.name] for f in sorted(files)}
        for f in files:
            stamps[f] = (f.stat().st_ino, f.stat().st_size, f.stat().st_mtime_ns)
        if stores and store.meta != stores[0].meta:
            raise ValueError(f'Mismatched policy shapes or dtypes at {label}')
        stores.append(store)
    names = stores[0].names
    print(len(names), 'tensors over', steps, 'using', torch.get_num_threads(), 'threads', flush=True)
    rows = {}
    start = time.monotonic()
    for i, name in enumerate(names, 1):
        rows[name] = measure(stores, name)
        if i == 1 or i % 40 == 0 or i == len(names):
            print(i, name, round(time.monotonic() - start, 1), 's', flush=True)
    for f, stamp in stamps.items():
        if (f.stat().st_ino, f.stat().st_size, f.stat().st_mtime_ns) != stamp:
            raise ValueError(f'Shard changed during scan: {f}')
    with args.output.open('x') as handle:
        json.dump(dict(steps=steps, evaluated_shards=hashes, tensors=rows), handle, allow_nan=False)
        handle.write('\n')


if __name__ == '__main__':
    main()
