"""Replay checkpoint differences on shared Gaussian probes of a frozen IAM input metric."""
import argparse
import json
from pathlib import Path
import time

import torch

from experiments.master_policy_geometry import load_state
from relex_replication.extrapolate import TensorStore, blocks


def response_grams(stores, name, master, inputs, metric_policy=None):
    # Project differences, not full weights, so nearby BF16 checkpoints retain precision.
    rows = len(stores) - 1
    grams = torch.zeros(2, rows, rows, dtype=torch.float64)
    for lo, hi, _, _ in blocks(stores[0].shape(name), chunk_elements=4_000_000):
        before = stores[0].read_block(name, lo, hi)
        projected = []
        for store in stores[1:]:
            after = store.read_block(name, lo, hi)
            projected.append((after.float() - before.float()) @ inputs)
            before = after
        expected = before if metric_policy is None else metric_policy.read_block(name, lo, hi)
        if not torch.equal(expected, master[lo:hi].bfloat16()):
            raise ValueError(f'Master does not match final weights for {name}')
        for gram, group in zip(grams, torch.stack(projected).chunk(2, dim=-1), strict=True):
            vectors = group.flatten(1).double()
            gram.addmm_(vectors, vectors.T)
    if not torch.isfinite(grams).all():
        raise ValueError(f'Nonfinite responses for {name}')
    return grams


def main():
    from transformers import AutoConfig, AutoModelForCausalLM

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--metric-run', type=Path, help='Use the paired IAM run for the input metric')
    parser.add_argument('--steps', type=int, nargs='+', default=[55, 100, 200, 300, 400, 500])
    parser.add_argument('--probes', type=int, default=128)
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args()
    steps = [0, *args.steps]
    if sorted(set(steps)) != steps or args.output.exists() or args.probes < 2 or args.probes % 2:
        raise ValueError('Need increasing steps, a new output path and an even probe count')
    metric_run = args.metric_run or args.run
    final = metric_run / f'resume/checkpoint-{steps[-1]}'
    step, group, state = load_state(final)
    metric_policy = None
    if metric_run != args.run:
        reference, run = [json.loads((p / 'run.json').read_text()) for p in (metric_run, args.run)]
        if reference['env'] != run['env'] or reference['config']['model'] != run['config']['model']:
            raise ValueError('Expected the same environment and base model')
        metric_policy = TensorStore(final)
    measured = 1 + (step - 1) // group['refresh'] * group['refresh']
    base = args.run / 'base_model'
    with torch.device('meta'):
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(base, local_files_only=True))
    names = [n + '.weight' for n, layer in model.named_modules()
             if isinstance(layer, torch.nn.Linear) and layer is not model.get_output_embeddings()]
    stores = [TensorStore(base)] + [TensorStore(args.run / f'trajectory/global_step_{s}') for s in steps[1:]]
    if any(s.meta != stores[0].meta for s in stores):
        raise ValueError('Inconsistent policies')
    gen = torch.Generator().manual_seed(args.seed)
    rows = {}
    start = time.monotonic()
    print(len(names), 'matrices at steps', steps, 'on metric from', measured, flush=True)
    for i, (name, pid) in enumerate(zip(names, group['params'], strict=True), 1):
        factor, master = state[pid]['factor'], state[pid]['master']
        m, n = stores[0].shape(name)
        if master.shape != (m, n) or factor.shape != (n, n) or master.dtype != torch.float32:
            raise ValueError(f'Inconsistent optimizer state for {name}')
        inputs = factor @ torch.randn(n, args.probes, generator=gen)
        grams = response_grams(stores, name, master, inputs, metric_policy)
        rows[name] = dict(outputs=m, elements=m*n, grams=grams.tolist())
        if i == 1 or i % 25 == 0 or i == len(names):
            print(i, name, round(time.monotonic() - start, 1), 's', flush=True)
    with args.output.open('x') as stream:
        json.dump(dict(steps=steps, seed=args.seed, metric_update=measured, probes=args.probes,
                       tensors=rows), stream, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
