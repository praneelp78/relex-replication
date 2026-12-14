"""How broadly does the text-mix effect occur across puzzles and token types?"""
import argparse
import json
from pathlib import Path

import torch

from experiments.knights_knaves_outcomes import write_table
from experiments.query_ablation.fixed_inputs import normalized_inputs, token_counts
from experiments.remove_early_component import QUERY
from experiments.replay_early_updates import read
from relex_replication.extrapolate import TensorStore


def compare(energy, early, late):
    """Compare two visible-text samples. Rows are matched puzzles, columns are token IDs."""
    counts = torch.stack((early, late)).double()
    lengths = counts.sum(-1)
    if (lengths <= 0).any() or (counts < 0).any() or not torch.isfinite(energy).all():
        raise ValueError('Invalid tokens or responses')
    per_item = (counts @ energy) / lengths
    totals = counts.sum(1)
    contributions = totals * energy / totals.sum(1, keepdim=True)
    delta = contributions[1] - contributions[0]
    top = int(delta.abs().argmax())
    # Renormalize after dropping the largest absolute contributor from both texts.
    keep = torch.arange(len(energy)) != top
    remaining = (totals[:, keep] @ energy[keep]) / totals[:, keep].sum(1)

    def ratio(pair):
        if not (pair > 0).all():
            raise ValueError('Degenerate response after filtering')
        return (pair[1] / pair[0]).sqrt().item()

    base, final = contributions.sum(1).tolist()
    return top, dict(questions=early.size(0), increased=int((per_item[1] > per_item[0]).sum()),
                     early_sq=base, late_sq=final, pooled_ratio=ratio(contributions.sum(1)),
                     equal_puzzle_ratio=ratio(per_item.mean(1)), top_early=int(totals[0, top]),
                     top_late=int(totals[1, top]), top_delta_sq=delta[top].item(), other_ratio=ratio(remaining))


@torch.inference_mode()
def run(base, policies, representations, evaluations, bases):
    ids, panels, tokenizer = token_counts(base, evaluations)
    eps = json.loads((base / 'config.json').read_text())['rms_norm_eps']
    inputs = [normalized_inputs(folder, ids, eps) for folder in representations]
    initial = read(TensorStore(base), QUERY).double()
    projectors = torch.load(bases, map_location='cpu', weights_only=True)
    for arm, path in policies:
        delta = read(TensorStore(path), QUERY).double() - initial
        for cut in (50, 25):
            basis = projectors[cut]
            for step, x in zip((100, 500), inputs, strict=True):
                # Use the low-dimensional coordinates directly, independent of the full projection replay.
                energy = ((x @ basis) @ (delta @ basis).T).square().sum(1)
                top, summary = compare(energy, panels['text100'], panels['text500'])
                token = int(ids[top])
                yield dict(arm=arm, band=f'bottom{cut}', input_step=step, top_id=token,
                           top_token=repr(tokenizer.decode([token])), **summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('base', 'evaluations', 'bases', 'output'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('--policy', dest='policies', nargs=2, action='append', metavar=('LABEL', 'END'), required=True)
    parser.add_argument('--representations', type=Path, nargs=2, metavar=('IAM100', 'IAM500'), required=True)
    args = vars(parser.parse_args())
    output = args.pop('output')
    if output.exists():
        parser.error('Choose a new output file')
    write_table(output, list(run(**args)))
