"""Compare rollout counts at equal updates and upper-bound IAM at equal token budgets."""

import csv
import subprocess
from pathlib import Path

from experiments.knights_knaves_groups import estimate, summarize
from experiments.knights_knaves_outcomes import write_table

root = Path(__file__).parent


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


rows = read(root.parent / "groups-200/moments.tsv") + read(root / "adamw-201-250.tsv")
blocks = summarize(rows)
write_table(root / "blocks.tsv", blocks)
a, m = ([estimate(r) for r in rows if r["optimizer"] == name] for name in ("AdamW", "IAM"))
assert len(a) == 250 and len(m) == 500
assert all(x["all_correct_min"] > y["all_correct_max"] for x, y in zip(a[200:250], m[200:250], strict=True))


def cumulative(records, include_prompt):
    tokens = low = high = 0
    for step, r in enumerate(records, 1):
        tokens += r["generated_tokens"] + (r["prompt_tokens"] if include_prompt else 0)
        low += r["correct_min"]
        high += r["correct_max"]
        yield dict(step=step, tokens=tokens, low=low, high=high)


budgets, bars = [], []
for basis in ("total", "generated"):
    candidates = list(cumulative(m, basis == "total"))
    for aw in cumulative(a, basis == "total"):
        if aw["step"] % 50:
            continue
        # Give IAM every correct answer from the entire update crossing AdamW's
        # token count, and use the least favorable admissible counts for AdamW.
        iam = next(v for v in candidates if v["tokens"] >= aw["tokens"])
        budgets.append(
            dict(
                basis=basis,
                **{f"adamw_{k}": v for k, v in aw.items()},
                **{f"iam_{k}": v for k, v in iam.items()},
                minimum_ratio=aw["low"] / iam["high"],
            )
        )
        if basis == "total":
            bars.append(
                {"Tokens": f"{aw['tokens'] / 1e6:.1f}M", "IAM upper bound": iam["high"], "AdamW lower bound": aw["low"]}
            )
write_table(root / "budgets.tsv", budgets)
write_table(root / "chart.tsv", bars)
subprocess.run(
    [
        "kuva",
        "bar",
        str(root / "chart.tsv"),
        "--header",
        "--label-col",
        "Tokens",
        "--y",
        "IAM upper bound,AdamW lower bound",
        "--palette",
        "wong",
        "--bar-width",
        "0.72",
        "--title",
        "AdamW produced more correct samples at every token budget",
        "--subtitle",
        "Qwen3-8B-Base   ·   Knights and Knaves   ·   IAM gets the entire update crossing each budget",
        "--x-label",
        "Cumulative prompt and generated tokens",
        "--y-label",
        "Correct training samples",
        "--y-min",
        "0",
        "--y-max",
        "45000",
        "--width",
        "1020",
        "--height",
        "440",
        "-o",
        str(root / "budgets.png"),
    ],
    check=True,
)
