"""Separate first-query input drift on fixed tokens from changes in generated text."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import torch

from experiments.paired_results import records
from experiments.remove_early_component import QUERY
from experiments.replay_early_updates import mean_and_ridge, metric, read
from relex_replication.data import CONFIGS, load_config
from relex_replication.envs import KnightsKnaves
from relex_replication.extrapolate import TensorStore


def token_counts(base, evaluations):
    from transformers import AutoTokenizer

    config = load_config(CONFIGS / 'qwen3_8b.json', 'kk')
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    prompts = {row['question_id']: tokenizer.encode(row['prompt'], add_special_tokens=False)
               for row in KnightsKnaves().test_rows(config)}
    panels = {'prompts': [Counter(ids) for ids in prompts.values()]}
    for step in (100, 500):
        folder = evaluations / f'raw-{step}'
        if json.loads((folder / 'evaluation.json').read_text())['config'] != config:
            raise ValueError('Unexpected evaluation recipe')
        rows = records(folder / 'generations.jsonl')
        if rows.keys() != prompts.keys() or any(r['prompt_tokens'] != len(prompts[q]) for q, r in rows.items()):
            raise ValueError('Incorrect questions or prompt token counts')
        # Re-encode visible text. Actual sampling IDs and stop tokens were not saved.
        panels[f'text{step}'] = [Counter(tokenizer.encode(rows[q]['response'], add_special_tokens=False))
                                 for q in prompts]
    ids = sorted({t for rows in panels.values() for row in rows for t in row})
    counts = {name: torch.tensor([[c[t] for t in ids] for c in rows]) for name, rows in panels.items()}
    return torch.tensor(ids), counts, tokenizer


def normalized_inputs(folder, ids, eps):
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

    weights = TensorStore(folder)
    embeddings = read(weights, 'model.embed_tokens.weight').index_select(0, ids)
    norm = Qwen3RMSNorm(embeddings.size(1), eps=eps).bfloat16()
    with torch.no_grad():
        norm.weight.copy_(read(weights, 'model.layers.0.input_layernorm.weight'))
    return norm(embeddings).double()


def products(left, right):
    # One row per input token or Cholesky column. Keep output-coordinate sums.
    return torch.stack((left.square().sum(1), right.square().sum(1), (left * right).sum(1)), dim=1)


def describe(gram):
    a, b, dot = gram.tolist()
    if not (a > 0 and b > 0):
        raise ValueError('Invalid response energy')
    return a, b, dot / (a * b) ** .5


def responses(left, right, samples, panels, factor, ridge):
    """Expectations of two frozen maps on identical inputs, with no isotropic ridge."""
    weight = products(left, right).sum(0)
    for step, x in samples.items():
        values = products(x @ left.T, x @ right.T)
        for name, counts in panels.items():
            if counts.shape != (len(x),) or counts.min() < 0 or counts.sum() == 0:
                raise ValueError('Invalid token histogram')
            total = counts.sum().item()
            yield step, name, total, describe(counts.double() @ values / total)
    regularized = products(factor.T @ left.T, factor.T @ right.T).sum(0)
    yield 497, 'training', '', describe(regularized - ridge * weight)


@torch.inference_mode()
def run(args):
    def snapshot(run, step):
        return run / f'trajectory/global_step_{step}'

    def query(folder):
        return read(TensorStore(folder), QUERY).double()

    base = args.iam / 'base_model'
    initial = query(base)
    if not torch.equal(initial, query(args.adamw / 'base_model')):
        raise ValueError('Different base queries')
    ids, counts, _ = token_counts(base, args.evaluations)
    panels = {name: c.sum(0) for name, c in counts.items()}
    eps = json.loads((base / 'config.json').read_text())['rms_norm_eps']
    samples = {step: normalized_inputs(folder, ids, eps)
               for step, folder in [(32, args.iam32), (100, args.iam100), (500, snapshot(args.iam, 500))]}
    print('Distinct tokens', len(ids), 'panel sizes', {k: v.sum().item() for k, v in panels.items()}, flush=True)
    checkpoint = args.iam / 'resume/checkpoint-500'
    collected, group, states = metric(checkpoint)
    first = states[group['params'][0]]
    if collected != 497 or not torch.equal(query(checkpoint), first['master'].bfloat16().double()):
        raise ValueError('Expected the IAM first query and step-497 input factor')
    factor = first['factor'].double()
    _, ridge = mean_and_ridge(factor, group['damping'])
    bases = torch.load(args.bases, map_location='cpu', weights_only=True)
    for cut in (25, 50):
        n = initial.size(1)
        if bases[cut].shape != (n, n * cut // 100):
            raise ValueError('Incorrect projector rank')
        torch.testing.assert_close(bases[cut].T @ bases[cut], torch.eye(n * cut // 100, dtype=torch.float64))
    for end in args.ends:
        start = 32 if end == 33 else 0
        iam_end = {32: args.iam32, 33: args.iam33, 100: args.iam100}[end]
        iam = query(iam_end) - (query(args.iam32) if start else initial)
        adam = query(snapshot(args.adamw, end)) - (query(snapshot(args.adamw, start)) if start else initial)
        for cut in (0, 25, 50):
            a, b = ((d @ bases[cut]) @ bases[cut].T if cut else d for d in (iam, adam))
            aw, bw, wc = describe(products(a, b).sum(0))
            for step, panel, tokens, (ax, bx, xc) in responses(a, b, samples, panels, factor, ridge):
                yield dict(start=start, end=end, band=f'bottom{cut}' if cut else 'all',
                           input_step=step, panel=panel, tokens=tokens, iam_weight_sq=aw, adamw_weight_sq=bw,
                           weight_cosine=wc, iam_response_sq=ax, adamw_response_sq=bx, response_cosine=xc)
            print('Measured', start, end, cut, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('iam', 'adamw', 'iam32', 'iam33', 'iam100', 'bases', 'evaluations', 'output'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('--ends', type=int, choices=(32, 33, 100), nargs='+', default=[32, 33, 100])
    args = parser.parse_args()
    with args.output.open('x') as f:
        for i, row in enumerate(run(args)):
            if i == 0:
                writer = csv.DictWriter(f, fieldnames=row, delimiter='\t', lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            f.flush()
