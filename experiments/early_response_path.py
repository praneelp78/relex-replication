"""Replay a dense GRPO prefix on fixed, paired IAM activation probes, one checkpoint at a time."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import torch

from experiments.engram.archive import restore
from experiments.master_policy_geometry import load_state
from experiments.replay_early_updates import read
from relex_replication.extrapolate import TensorStore

ARMS = ('iam', 'adamw')


@contextmanager
def snapshot(run, step, scratch):
    trajectory = run / 'trajectory'
    folder = trajectory / f'global_step_{step}'
    if (folder / 'model.safetensors').exists() or (folder / 'model.safetensors.index.json').exists():
        yield TensorStore(folder)
        return
    # The archive reader verifies the restored SHA-256. Materialize only in private scratch.
    with TemporaryDirectory(dir=scratch, prefix='response-') as temp:
        path = Path(temp) / 'model.safetensors.xor.gz'
        for link in (path, path.with_suffix('.sha256')):
            link.symlink_to((folder / link.name).resolve(strict=True))
        restore(path, trajectory / 'global_step_1/model.safetensors')
        yield TensorStore(Path(temp))


def fixed_inputs(base, checkpoint, probes, seed):
    from transformers import AutoConfig, AutoModelForCausalLM

    step, group, states = load_state(checkpoint)
    collected = 1 + (step - 1) // group['refresh'] * group['refresh']
    final = TensorStore(checkpoint)
    with torch.device('meta'):
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(base.root, local_files_only=True))
    names = [name + '.weight' for name, module in model.named_modules()
             if isinstance(module, torch.nn.Linear) and module is not model.get_output_embeddings()]
    inputs = {}
    gen = torch.Generator().manual_seed(seed)
    for name, pid in zip(names, group['params'], strict=True):
        state = states[pid]
        m, n = base.shape(name)
        if state['factor'].shape != (n, n) or not torch.equal(
                state['master'].bfloat16(), read(final, name)):
            raise ValueError(f'Metric and policy disagree for {name}')
        inputs[name] = state['factor'] @ torch.randn(n, probes, generator=gen)
    return collected, inputs


def projected(store, base, inputs):
    probes = next(iter(inputs.values())).size(1)
    output = torch.empty(sum(len(w) for w in base.values()), probes)
    offset = 0
    for name, weights in base.items():
        current = read(store, name)
        if current.shape != weights.shape:
            raise ValueError(f'Inconsistent weight shape for {name}')
        end = offset + len(weights)
        torch.mm(current.float().sub_(weights.float()), inputs[name], out=output[offset:end])
        offset = end
    return output


def grams(responses):
    """Two independent probe halves. Rows alternate IAM, AdamW in increasing checkpoint order."""
    steps = sorted(responses)
    values = [x for k in steps for x in responses[k]]
    width, probes = values[0].shape
    if probes % 2 or not probes or not width or any(x.shape != (width, probes) for x in values):
        raise ValueError('Need the same output shape and an even number of probes')
    sums = torch.zeros(2, len(values), len(values), dtype=torch.float64)
    for start in range(0, width, 8192):
        block = torch.stack([x[start:start + 8192] for x in values])
        for acc, half in zip(sums, block.chunk(2, dim=-1), strict=True):
            rows = half.flatten(1).double()
            acc.addmm_(rows, rows.T)
    if not torch.isfinite(sums).all():
        raise ValueError('Nonfinite response')
    return steps, sums / (width * (probes // 2))


@torch.inference_mode()
def scan(args):
    if args.start < 1 or args.end < args.start or args.probes <= 0 or args.probes % 2:
        raise ValueError('Invalid step range or probe count')
    runs = (args.iam, args.adamw)
    bases = [TensorStore(run / 'base_model') for run in runs]
    if bases[0].meta != bases[1].meta:
        raise ValueError('Mismatched base model shapes or dtypes')
    started = time.monotonic()
    collected, inputs = fixed_inputs(bases[0], args.checkpoint, args.probes, args.seed)
    base = {name: read(bases[0], name).clone() for name in inputs}
    if not all(torch.equal(w, read(bases[1], name)) for name, w in base.items()):
        raise ValueError('Different hidden base weights')
    meta = dict(arms=ARMS, probes=args.probes, seed=args.seed, metric=collected,
                outputs=sum(len(w) for w in base.values()), matrices=len(base))
    print('Ready', meta, flush=True)
    # Retain step one and two preceding responses. This supports an analysis excluding
    # initialization and a split between adjacent and nonadjacent update products.
    responses = {}
    for step in [1, *range(max(2, args.start - 2), args.end + 1)]:
        responses = {t: pair for t, pair in responses.items() if t == 1 or t >= step - 2}
        responses[step] = []
        for run in runs:
            with snapshot(run, step, args.scratch) as store:
                if store.meta != bases[0].meta:
                    raise ValueError(f'Policy metadata mismatch at {run}, step {step}')
                responses[step].append(projected(store, base, inputs))
        if step >= args.start:
            steps, gram = grams(responses)
            yield dict(**meta, steps=steps, grams=gram.tolist())
            rms = gram.mean(0).diagonal()[-2:].sqrt().tolist()
            print(step, 'net RMS', rms, 'elapsed seconds', round(time.monotonic() - started, 1), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('iam', 'adamw', 'checkpoint', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--scratch', type=Path, help='Private temporary restore parent')
    parser.add_argument('--probes', type=int, default=128)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--start', type=int, default=1)
    parser.add_argument('--end', type=int, default=55)
    args = parser.parse_args()
    with args.output.open('x') as f:
        for row in scan(args):
            f.write(json.dumps(row, allow_nan=False) + '\n')
            f.flush()
