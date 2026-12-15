"""Contrast the highest possible IAM count with the lowest possible AdamW count."""

import csv
import subprocess
import sys
from pathlib import Path

from experiments.knights_knaves_groups import estimate
from experiments.knights_knaves_outcomes import write_table

root = Path(__file__).parent
with (root / "moments.tsv").open() as f:
    steps = {(r["optimizer"], int(r["step"])): estimate(r) for r in csv.DictReader(f, delimiter="\t")}

points = []
for start in range(151, 201, 10):
    point = {"Updates": f"{start}–{start + 9}"}
    for arm, bound in [("IAM", "max"), ("AdamW", "min")]:
        rows = [steps[arm, i] for i in range(start, start + 10)]
        count = sum(r[f"all_correct_{bound}"] for r in rows)
        point[f"{arm} {bound}imum"] = 100 * count / sum(r["groups"] for r in rows)
    points.append(point)
table = root / "bounds.tsv"
write_table(table, points)
subprocess.run(
    [
        "kuva",
        "bar",
        str(table),
        "--header",
        "--label-col",
        "Updates",
        "--y",
        "IAM maximum,AdamW minimum",
        "--palette",
        "wong",
        "--bar-width",
        "0.68",
        "--title",
        "AdamW solved more training puzzles on all eight attempts",
        "--subtitle",
        "Qwen3-8B-Base   ·   Knights and Knaves   ·   320 prompt groups per optimizer in each interval",
        "--x-label",
        "GRPO updates",
        "--y-label",
        "Groups with 8 of 8 correct (%)",
        "--y-min",
        "0",
        "--y-max",
        "50",
        "--width",
        "890",
        "--height",
        "410",
        "-o",
        sys.argv[1],
    ],
    check=True,
)
