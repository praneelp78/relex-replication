"""Bound which prompts supplied a within-group correctness comparison to GRPO."""

import csv
from collections import defaultdict
from pathlib import Path

from experiments.knights_knaves_groups import estimate
from experiments.knights_knaves_outcomes import write_table

HERE = Path(__file__).resolve().parent
FIRST = 301


def classify(mixed, correct_max, unscorable_max):
    # A mixed group lacking a correct answer consumes at least one unscorable
    # completion, since every complete wrong assignment receives the same reward.
    # The same counting argument covers mixed groups with any unscorable answer.
    return dict(
        mixed=mixed,
        mixed_all_scorable_min=max(0, mixed - unscorable_max),
        mixed_no_solution_min=max(0, mixed - correct_max),
    )


def bounds(row):
    e = estimate(row)
    mixed = e["groups"] - e["uniform_groups"]
    # Even the smallest possible count of uniform successes consumes eight
    # correct answers per group. Only the remainder can land in mixed groups.
    available = e["correct_max"] - 8 * e["all_correct_min"]
    return dict(
        groups=e["groups"],
        completions=e["completions"],
        correct_min=e["correct_min"],
        correct_max=e["correct_max"],
        all_correct_min=e["all_correct_min"],
        all_correct_max=e["all_correct_max"],
        **classify(mixed, available, e["completions"] - e["scorable_min"]),
    )


def summarize(rows):
    by_run = defaultdict(list)
    prompts = {}
    for row in rows:
        run = row["size"], row["optimizer"]
        step = int(row["step"])
        if step != FIRST + len(by_run[run]):
            raise ValueError(f"Nonconsecutive history for {run} at {step}")
        if prompts.setdefault(step, row["prompt_tokens"]) != row["prompt_tokens"]:
            raise ValueError(f"Unmatched prompt counts at {step}")
        by_run[run].append(bounds(row))
    with (HERE / "sources.tsv").open() as f:
        expected = {(r["size"], r["optimizer"]): int(r["step"]) for r in csv.DictReader(f, delimiter="\t")}
    if {run: FIRST + len(h) - 1 for run, h in by_run.items()} != expected:
        raise ValueError("Missing or truncated history")
    out = []
    for (size, arm), history in by_run.items():
        for i in range(0, len(history), 50):
            group = history[i : i + 50]
            totals = {key: sum(r[key] for r in group) for key in group[0]}
            out.append(dict(size=size, optimizer=arm, first=FIRST + i, last=FIRST + i + len(group) - 1, **totals))
    return out


if __name__ == "__main__":
    with (HERE / "moments.tsv").open() as f:
        data = summarize(csv.DictReader(f, delimiter="\t"))
    write_table(HERE / "groups.tsv", data)
