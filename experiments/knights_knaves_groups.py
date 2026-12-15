"""Bound how often all eight samples solved the same training puzzle from GRPO logs."""

import argparse
import csv
from pathlib import Path

from experiments.knights_knaves_outcomes import write_table
from experiments.knights_knaves_training_accuracy import compatible_histograms, unanimous_bounds


def estimate(row, *, groups=32):
    samples = 8
    n = groups * samples
    uniform = float(row["frac_reward_zero_std"]) * groups
    clipped = float(row["clipped_ratio"]) * n
    if not uniform.is_integer() or not clipped.is_integer() or not 0 <= clipped <= n:
        raise ValueError("Invalid GRPO group or clipping fraction")
    uniform = int(uniform)
    candidates = []
    for counts in compatible_histograms(n, float(row["reward"]), float(row["reward_std"])):
        bounds = unanimous_bounds(counts, samples, uniform)
        if bounds is not None:
            correct, wrong, _, _ = counts
            candidates.append((correct, correct + wrong, *bounds))
    if not candidates:
        raise ValueError("No grouping consistent with the logged reward moments")
    return dict(
        groups=groups,
        completions=n,
        uniform_groups=uniform,
        all_correct_min=min(r[2] for r in candidates),
        all_correct_max=max(r[3] for r in candidates),
        correct_min=min(r[0] for r in candidates),
        correct_max=max(r[0] for r in candidates),
        scorable_min=min(r[1] for r in candidates),
        scorable_max=max(r[1] for r in candidates),
        clipped=int(clipped),
        generated_tokens=int(row["generated_tokens"]),
        prompt_tokens=int(row["prompt_tokens"]),
    )


def summarize(rows):
    by_arm = {}
    for row in rows:
        arm = by_arm.setdefault(row["optimizer"], [])
        if int(row["step"]) != len(arm) + 1:
            raise ValueError("Missing or repeated update")
        arm.append(estimate(row))
    if set(by_arm) != {"IAM", "AdamW"}:
        raise ValueError("Expected both optimizers")
    for a, b in zip(by_arm["IAM"], by_arm["AdamW"], strict=False):
        if a["prompt_tokens"] != b["prompt_tokens"]:
            raise ValueError("Unmatched prompt token totals")
    out = []
    for name, arm in by_arm.items():
        for i in range(0, len(arm), 50):
            block = arm[i : i + 50]
            totals = {k: sum(r[k] for r in block) for k in block[0]}
            out.append(dict(optimizer=name, first=i + 1, last=i + len(block), **totals))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("moments", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.moments.open() as f:
        write_table(args.output, summarize(csv.DictReader(f, delimiter="\t")))
