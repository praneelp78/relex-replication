"""Measure exact Frobenius alignment of two successive displacements in the selected matrices."""
import argparse
import json
import math
from pathlib import Path

import torch

from relex_replication.extrapolate import TensorStore, blocks


def alignment(terms):
    earlier, later, dot = terms
    denominator = math.sqrt(earlier * later)
    return dot / denominator if denominator else None


def measure(run, start, end, names):
    base = TensorStore(run / "base_model")
    middle, final = [TensorStore(run / f"trajectory/global_step_{step}") for step in (start, end)]
    totals = torch.zeros(3, dtype=torch.float64)
    rows = []
    for name in names:
        if len(base.shape(name)) != 2 or not (base.meta[name] == middle.meta[name] == final.meta[name]):
            raise ValueError(f"Inconsistent hidden weight {name}")
        terms = torch.zeros_like(totals)
        for lo, hi, _, _ in blocks(base.shape(name)):
            ref = middle.read_block(name, lo, hi).float()
            earlier = ref - base.read_block(name, lo, hi).float()
            later = final.read_block(name, lo, hi).float() - ref
            for i, product in enumerate((earlier.square(), later.square(), earlier * later)):
                terms[i] += product.sum(dtype=torch.float64)
        totals += terms
        earlier, later, dot = terms.tolist()
        rows.append(dict(weight=name, cosine=alignment((earlier, later, dot)),
                         earlier_frobenius_norm=math.sqrt(earlier), later_frobenius_norm=math.sqrt(later)))
    earlier, later, dot = totals.tolist()
    return dict(start_step=start, end_step=end, cosine=alignment((earlier, later, dot)),
                earlier_frobenius_norm=math.sqrt(earlier), later_frobenius_norm=math.sqrt(later), layers=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--start-step", type=int, required=True)
    p.add_argument("--end-step", type=int, required=True)
    p.add_argument("--layers-from", type=Path, required=True, help="first_step_metric.py JSON naming the same matrices")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if not 0 < args.start_step < args.end_step:
        p.error("expected 0 < start-step < end-step")
    names = [row["weight"] for row in json.loads(args.layers_from.read_text())["layers"]]
    if not names or len(set(names)) != len(names):
        p.error("expected a nonempty list of distinct weights")
    args.output.write_text(json.dumps(measure(args.run, args.start_step, args.end_step, names), allow_nan=False) + "\n")
