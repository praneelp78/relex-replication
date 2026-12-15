"""Bound when AdamW exceeded total correct samples in IAM's first 500 steps."""

import csv
from itertools import accumulate
from pathlib import Path

from experiments.knights_knaves_groups import estimate, summarize
from experiments.knights_knaves_outcomes import write_table

root = Path(__file__).parent


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def curve(rows, name):
    records = [estimate(r) for r in rows if r["optimizer"] == name]
    return [
        dict(
            step=i,
            tokens=row["generated_tokens"] + row["prompt_tokens"],
            generated=row["generated_tokens"],
            low=row["correct_min"],
            high=row["correct_max"],
            mixed_groups=row["groups"] - row["uniform_groups"],
        )
        for i, row in enumerate(accumulate(records, lambda a, b: {k: a[k] + b[k] for k in a}), 1)
    ]


def main():
    rows = (
        read(root.parent / "groups-200/moments.tsv")
        + read(root.parent / "groups-250/adamw-201-250.tsv")
        + read(root / "adamw-251-300.tsv")
    )
    blocks = summarize(rows)
    write_table(root / "blocks.tsv", blocks)
    adam, iam = curve(rows, "AdamW"), curve(rows, "IAM")
    assert len(adam) == 300 and len(iam) == 500
    # Ranges are count bounds, not confidence intervals. Include the entire
    # first IAM update reaching the specified token budget.
    possible = next(x for x in adam if x["high"] > iam[-1]["low"])
    certain = next(x for x in adam if x["low"] > iam[-1]["high"])
    output = [
        dict(optimizer="AdamW", point="earliest possible", **possible),
        dict(optimizer="AdamW", point="first guaranteed", **certain),
        dict(optimizer="AdamW", point="300 updates", **adam[-1]),
        dict(optimizer="IAM", point="300 updates", **iam[299]),
        dict(
            optimizer="IAM",
            point="first matching total tokens",
            **next(x for x in iam if x["tokens"] >= adam[-1]["tokens"]),
        ),
        dict(
            optimizer="IAM",
            point="first matching generated tokens",
            **next(x for x in iam if x["generated"] >= adam[-1]["generated"]),
        ),
        dict(optimizer="IAM", point="500 updates", **iam[-1]),
    ]
    write_table(root / "crossing.tsv", output)


if __name__ == "__main__":
    main()
