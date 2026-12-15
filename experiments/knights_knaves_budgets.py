"""Locate real IAM checkpoints bracketing AdamW training budgets without using their scores."""

import argparse
import csv
from pathlib import Path

from experiments.knights_knaves_comparison import outcomes, scores
from experiments.knights_knaves_grid import paired_counts
from experiments.knights_knaves_outcomes import write_table

CHECKPOINTS = (0, 55, 100, 200, 300, 400, 500)
BUDGETS = ("accepted_completions", "retained_seconds", "elapsed_seconds", "generated_tokens", "total_tokens")


def read(path):
    with path.open() as fp:
        return list(csv.DictReader(fp, delimiter="\t"))


def costs(arm, updates):
    spent = {k: 0 for k in BUDGETS}
    result = [dict(arm=arm, step=0, **spent)]
    discarded = {"iam": (41, 4, 623), "adamw": (251, 150, 15623)}
    restart, missed, lost = discarded[arm]
    for i, row in enumerate(updates, 1):
        if i != int(row["update"]) or int(row["completions"]) != 256:
            raise ValueError(f"Invalid {arm} update or batch at {i}")
        if int(row["metric_refresh"]) != int(arm == "iam" and i % 16 == 1):
            raise ValueError(f"Invalid refresh at {i}")
        if (int(row["discarded_completions"]), int(row["discarded_seconds"])) != (
            (missed * 256, lost) if i == restart else (0, 0)
        ):
            raise ValueError(f"Invalid discarded tail at {i}")
        delta = int(row["retained_seconds"])
        generated = int(row["generated_tokens"])
        prompts = int(row["prompt_tokens"])
        if min(delta, generated, prompts) <= 0:
            raise ValueError("Nonpositive time or token count")
        spent["accepted_completions"] += 256
        spent["retained_seconds"] += delta
        spent["elapsed_seconds"] += delta + int(row["discarded_seconds"])
        spent["generated_tokens"] += generated
        spent["total_tokens"] += generated + prompts
        result.append(dict(arm=arm, step=i, **spent))
    return result


def plan(controls, iam):
    output = []
    published = [r for r in iam if r["step"] in CHECKPOINTS]
    for control in controls:
        step = control["step"]
        if not step or step not in CHECKPOINTS:
            continue
        for field in BUDGETS:
            limit = control[field]
            below = max(r["step"] for r in published if r[field] <= limit)
            above = min((r["step"] for r in published if r[field] >= limit), default=None)
            exact = max(r["step"] for r in iam if r[field] <= limit)
            output.append(
                dict(
                    adamw_step=step,
                    budget=field,
                    adamw_cost=limit,
                    iam_last_step_within=exact,
                    iam_checkpoint_within=below,
                    iam_cost_within=iam[below][field],
                    iam_checkpoint_at_or_above=above,
                    iam_cost_at_or_above=iam[above][field] if above is not None else "NA",
                )
            )
    return output


def paired_budgets(root, matches):
    iam, adamw = (outcomes(root / arm / "puzzle-outcomes.tsv") for arm in ("iam", "adamw"))
    if iam.keys() != adamw.keys() or any(iam[k]["gold_roles"] != adamw[k]["gold_roles"] for k in iam):
        raise ValueError("Mismatched test puzzles")
    pairs = {
        (m["adamw_step"], m[key])
        for m in matches
        for key in ("iam_checkpoint_within", "iam_checkpoint_at_or_above")
        if m[key] is not None
    }
    for x, y in sorted(pairs):
        before = scores(iam, f"raw-{y}" if y else "base")
        after = scores(adamw, f"raw-{x}")
        common = {k: v for k, v in after.items() if before[k]["parsed"] and v["parsed"]}
        delta = paired_counts(after, before)
        shared = paired_counts(common, before)
        yield dict(
            adamw_step=x,
            iam_step=y,
            iam_correct=sum(v["correct"] for v in before.values()),
            adamw_correct=sum(v["correct"] for v in after.values()),
            adamw_minus_iam_pp=delta["difference_pp"],
            paired_lo=delta["paired_95_lo"],
            paired_hi=delta["paired_95_hi"],
            adamw_only=delta["repairs"],
            iam_only=delta["regressions"],
            both_scorable=len(common),
            shared_adamw_only=shared["repairs"],
            shared_iam_only=shared["regressions"],
        )


def run(root):
    iam, adamw = (read(root / arm / "training-updates.tsv") for arm in ("iam", "adamw"))
    if len(iam) != 500 or len(adamw) != 500:
        raise ValueError("Expected two complete 500-update trajectories")
    for a, b in zip(iam, adamw, strict=True):
        if a["prompt_tokens"] != b["prompt_tokens"]:
            raise ValueError(f"Prompt totals differ at step {a['update']}")
    left, right = costs("iam", iam), costs("adamw", adamw)
    matches = plan(right, left)
    paired = list(paired_budgets(root, matches))
    write_table(root / "budgets.tsv", [r for r in left + right if r["step"] in CHECKPOINTS])
    write_table(root / "brackets.tsv", matches)
    write_table(root / "paired-budgets.tsv", paired)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Directory containing the 8B iam/ and adamw/ results")
    run(parser.parse_args().results)
