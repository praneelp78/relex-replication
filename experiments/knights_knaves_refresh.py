"""Bound the savings from speeding up only IAM's scheduled refresh updates."""

import argparse
import csv
import subprocess
from pathlib import Path

from experiments.knights_knaves_outcomes import ordinary_checkpoints, write_table


def compare(iam, adamw, gpus):
    """Charge discarded work once in every scenario. Only accepted refresh intervals are waived."""
    iam_time = adam_time = waived = refreshes = 0
    slower = shorter = both = 0
    rows = []
    for step, (a, b) in enumerate(zip(iam, adamw, strict=True), 1):
        if (a["update"] != step or b["update"] != step or a["completions"] != b["completions"]
                or a["prompt_tokens"] != b["prompt_tokens"] or b["metric_refresh"]
                or a["metric_refresh"] not in (0, 1) or min(a["retained_seconds"], b["retained_seconds"]) <= 0):
            raise ValueError(f"Inconsistent comparison at update {step}")
        iam_time += a["retained_seconds"] + a["discarded_seconds"]
        adam_time += b["retained_seconds"] + b["discarded_seconds"]
        if a["metric_refresh"]:
            refreshes += 1
            waived += a["retained_seconds"]
        else:
            longer = a["retained_seconds"] > b["retained_seconds"]
            fewer = a["generated_tokens"] < b["generated_tokens"]
            slower += longer
            shorter += fewer
            both += longer and fewer
        rows.append(dict(
            update=step, refreshes=refreshes, refresh_interval_seconds=waived,
            iam_h100_hours=iam_time * gpus / 3600, adamw_h100_hours=adam_time * gpus / 3600,
            iam_excluding_refresh_h100_hours=(iam_time - waived) * gpus / 3600,
            nonrefresh_iam_slower=slower, nonrefresh_iam_fewer_tokens=shorter,
            nonrefresh_iam_slower_with_fewer_tokens=both,
        ))
    return rows


def updates(path):
    fields = ("update", "completions", "prompt_tokens", "generated_tokens", "retained_seconds",
              "discarded_seconds", "metric_refresh")
    with path.open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            yield {k: int(row[k]) for k in fields}


def plot(rows, size, output):
    end = rows[-1]
    names = [f"IAM ({end['iam_h100_hours']:.2f})", f"IAM bound ({end['iam_excluding_refresh_h100_hours']:.2f})",
             f"AdamW ({end['adamw_h100_hours']:.2f})"]
    lines = ["Update\t" + "\t".join(names), "0\t0\t0\t0"]
    for r in rows:
        lines.append(f"{r['update']}\t{r['iam_h100_hours']}\t"
                     f"{r['iam_excluding_refresh_h100_hours']}\t{r['adamw_h100_hours']}")
    subprocess.run([
        "kuva", "line", "-", "--header", "--x", "Update", "--y", ",".join(names),
        "--legend", "--palette", "wong", "--stroke-width", "2.6", "--na-strategy", "error",
        "--title", f"{size.upper()} Knights and Knaves training cost",
        "--subtitle", f"The IAM bound assigns zero time to all {end['refreshes']} refresh updates.",
        "--x-min", "0", "--y-min", "0", "--x-max", str(len(rows)), "--x-label", "GRPO updates",
        "--y-label", "Cumulative H100-hours", "--width", "960", "--height", "465", "-o", str(output),
    ], input="\n".join(lines) + "\n", text=True, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--size", choices=("4b", "8b"), required=True)
    parser.add_argument("--gpus", type=int, required=True, help="Actual H100 count per run")
    args = parser.parse_args()
    rows = compare(updates(args.root / "iam/training-updates.tsv"),
                   updates(args.root / "adamw/training-updates.tsv"), args.gpus)
    checkpoints = [int(tag[4:]) for tag in ordinary_checkpoints(args.size) if tag.startswith("raw-")]
    if len(rows) != max(checkpoints) or args.gpus <= 0 or not rows[0]["refreshes"]:
        parser.error("Expected full IAM and AdamW trajectories and a positive GPU count")
    write_table(args.root / "refresh-costs.tsv", [rows[step - 1] for step in checkpoints])
    plot(rows, args.size, args.root / "refresh-costs.svg")
