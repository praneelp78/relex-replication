"""Audit completed 8B development runs, including partial sets of treatment arms."""

import argparse
import json
import math
from itertools import combinations
from pathlib import Path
from statistics import mean, stdev

from experiments.iam_extension.compare import audit, weight_digest
from experiments.iam_extension.repair import ARMS, DEV_PER_SIZE, PROMPTS, SAMPLES, STEPS, config, verify_history
from experiments.knights_knaves_grid import paired_counts
from experiments.knights_knaves_groups import estimate
from experiments.knights_knaves_outcomes import write_table
from relex_replication.data import sha256_file
from relex_replication.envs import KnightsKnaves

# Both ranks independently reproduced this design against the pinned base before training.
BASE_WEIGHTS = "e33d21a2e1cb1d06bbb208cdbc6d86b763fb4a0c91eb5ed8d532f3f7ffb3bef5"
PLAN = "13e8722ed7b04cf762e93a7cc4d3894195589949d414ed568f581448c0e3e74a"


def training(name, state, plan):
    verify_history(state, plan)
    rows = state["log_history"]
    counts = []
    for r, tokens in zip(rows, plan["prompt_tokens"], strict=True):
        row = dict(
            **r,
            clipped_ratio=r["completions/clipped_ratio"],
            prompt_tokens=tokens,
            generated_tokens=r["completions/mean_length"] * PROMPTS * SAMPLES,
        )
        counts.append(estimate(row, groups=PROMPTS))
    for i, j in ((0, 16), (16, STEPS), (0, STEPS)):
        block = rows[i:j]
        sums = {k: sum(c[k] for c in counts[i:j]) for k in counts[0]}
        out = dict(arm=name, first=i + 1, last=j, **sums, net_rms_from_base=block[-1]["net_rms"])
        for key in ("reward", "entropy", "grad_norm", "rms", "changed", "descent_cos", "prior_cos"):
            vals = [r[key] for r in block if r[key] is not None]
            if not all(math.isfinite(v) for v in vals):
                raise ValueError(f"Invalid {key} for {name}")
            out[f"mean_{key}"] = mean(vals) if vals else None
            if key.endswith("_cos"):
                out[f"n_{key}"] = len(vals)
        yield out


def pairs(answers):
    for ref, arm in combinations(answers, 2):
        before, after = answers[ref], answers[arm]
        if before.keys() != after.keys():
            raise ValueError("Unmatched development puzzles")
        shared = {k: r for k, r in after.items() if r["reward"] in (-0.5, 3) and before[k]["reward"] in (-0.5, 3)}
        common = paired_counts(shared, before) if len(shared) >= 2 else {}
        delta = paired_counts(after, before)
        yield dict(
            reference=ref, arm=arm, **delta, both_parseable=len(shared), **{f"common_{k}": common.get(k) for k in delta}
        )


def factorial(answers):
    # Difference in differences is paired within puzzle. These are descriptive,
    # unadjusted intervals over puzzles with a single training seed.
    order = ["iam", "iam-x8", "iam-m90", "iam-x8-m90"]
    if not set(order) <= answers.keys():
        return
    scores = [[int(answers[arm][q]["correct"]) for arm in order] for q in answers["iam"]]
    for label, weights in (
        ("scale", (-0.5, 0.5, -0.5, 0.5)),
        ("momentum", (-0.5, -0.5, 0.5, 0.5)),
        ("interaction", (1, -1, -1, 1)),
    ):
        changes = [100 * sum(x * w for x, w in zip(row, weights, strict=True)) for row in scores]
        delta = mean(changes)
        margin = 1.96 * stdev(changes) / math.sqrt(len(changes))
        yield dict(effect=label, difference_pp=delta, paired_95_lo=delta - margin, paired_95_hi=delta + margin)


def report(root, out):
    if sha256_file(root / "plan.json") != PLAN:
        raise ValueError("Development plan differs from the preflight receipt")
    plan = json.loads((root / "plan.json").read_text())
    scores, rows, dynamics = {}, [], []
    for name in ["base", *ARMS]:
        result = root / f"{name}-result.json"
        if not result.exists():
            continue
        result = json.loads(result.read_text())
        folder = root / "dev" / name
        manifest = json.loads((folder / "evaluation.json").read_text())
        base = Path(manifest["config"]["model"]["id"])
        cfg = config(base, plan["dev"], name)
        if not manifest.get("disable_custom_all_reduce") or result["name"] != name:
            raise ValueError(f"Wrong deployment settings for {name}")
        if result["summary"] != json.loads((folder / "summary.json").read_text()):
            raise ValueError(f"Stale score for {name}")
        model = Path(manifest["model"]["path"])
        if name == "base":
            files = manifest["model"]["files"]
            if model != base or files["tokenizer.json"] != plan["tokenizer"] or weight_digest(files) != BASE_WEIGHTS:
                raise ValueError("Incorrect base evaluation")
        else:
            dest = root / name
            if model.parts[-3:] != (name, "resume", f"checkpoint-{STEPS}"):
                raise ValueError(f"Incorrect checkpoint for {name}")
            if json.loads((dest / "run.json").read_text()) != dict(env="kk", world_size=2, config=cfg):
                raise ValueError(f"Incorrect run recipe for {name}")
            dynamics.extend(training(name, json.loads((dest / "metrics.json").read_text()), plan))
        questions = {r["question_id"]: r for r in KnightsKnaves().test_rows(cfg)}
        row, scores[name] = audit(folder, cfg, questions, expected=5 * DEV_PER_SIZE)
        row.update(
            arm=name,
            checkpoint=0 if name == "base" else STEPS,
            training_seconds=result["training_seconds"],
            evaluation_seconds=result["evaluation_seconds"],
        )
        rows.append(row)
    if not rows:
        raise ValueError("No complete evaluations")
    out.mkdir(parents=True, exist_ok=False)
    for label, values in (
        ("development", rows),
        ("training", dynamics),
        ("pairs", list(pairs(scores))),
        ("factorial", list(factorial(scores))),
    ):
        if values:
            write_table(out / f"{label}.tsv", values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report(args.root, args.output)
