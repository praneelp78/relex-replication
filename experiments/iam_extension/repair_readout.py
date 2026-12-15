"""Audit completed 8B development runs, including partial sets of treatment arms."""

import argparse
import json
import math
import re
from itertools import combinations
from pathlib import Path
from statistics import mean, median, stdev

from experiments.iam_extension.compare import audit, weight_digest
from experiments.iam_extension.repair import ARMS, DEV_PER_SIZE, PROMPTS, SAMPLES, STEPS, config, verify_history
from experiments.knights_knaves_grid import paired_counts
from experiments.knights_knaves_groups import estimate
from experiments.knights_knaves_outcomes import positions, shuffled_roles, write_table
from experiments.paired_results import records
from relex_replication._vendor.logic_rl import kk
from relex_replication.data import sha256_file
from relex_replication.envs import KK_PREFIX, KnightsKnaves, quietly

# Both ranks independently reproduced this design against the pinned base before training.
BASE_WEIGHTS = "e33d21a2e1cb1d06bbb208cdbc6d86b763fb4a0c91eb5ed8d532f3f7ffb3bef5"
PLAN = "13e8722ed7b04cf762e93a7cc4d3894195589949d414ed568f581448c0e3e74a"


def movement(rows):
    """Use the full prefix because the probe measures net distance from initialization."""
    steps = [r["rms"] for r in rows]
    net = rows[-1]["net_rms"]
    if not all(math.isfinite(x) and x >= 0 for x in [*steps, net]):
        raise ValueError("Invalid movement in sampled weights")
    if net > sum(steps) * 1.0001:
        raise ValueError("Net displacement exceeds path length")
    scale = math.hypot(*steps)
    return dict(
        net_rms_from_base=net,
        rms_step_from_base=scale / math.sqrt(len(rows)),
        accumulation_from_base=net / scale if scale else None,
    )


def training(name, state, plan, *, prompts=PROMPTS, steps=STEPS, split_at=16):
    verify_history(state, plan, prompts=prompts, steps=steps)
    rows = state["log_history"]
    counts = []
    for r, tokens in zip(rows, plan["prompt_tokens"], strict=True):
        row = dict(
            **r,
            clipped_ratio=r["completions/clipped_ratio"],
            prompt_tokens=tokens,
            generated_tokens=r["completions/mean_length"] * prompts * SAMPLES,
        )
        counts.append(estimate(row, groups=prompts))
    for i, j in ((0, split_at), (split_at, steps), (0, steps)):
        block = rows[i:j]
        sums = {k: sum(c[k] for c in counts[i:j]) for k in counts[0]}
        out = dict(arm=name, first=i + 1, last=j, **sums, **movement(rows[:j]))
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


def by_base_outcome(answers):
    """Separate gains on previously missed puzzles from retention of base solves."""
    if "base" not in answers:
        return
    base = answers["base"]
    for solved in (False, True):
        ids = [q for q, row in base.items() if bool(row["correct"]) == solved]
        if len(ids) < 2:
            continue
        group = {name: {q: rows[q] for q in ids} for name, rows in answers.items() if name != "base"}
        for comparison in pairs(group):
            ref, arm = comparison["reference"], comparison["arm"]
            yield dict(
                base_correct=solved,
                questions=len(ids),
                reference_correct=sum(r["correct"] for r in group[ref].values()),
                arm_correct=sum(r["correct"] for r in group[arm].values()),
                **comparison,
            )


def role_checks(name, questions, scores, generations):
    """Audit missing names in rejected assignments and shuffle scorable roles within puzzle size."""
    items = []
    rejected = missing = full_count = full_missing = 0
    for qid, puzzle in questions.items():
        names, gold = positions(puzzle)
        score = scores[qid]
        answer, _ = quietly(kk.extract_solution, KK_PREFIX + generations[qid]["response"])
        parsed = quietly(kk.parse_model_answer, answer, names) if score["format_valid"] and answer else None
        roles = "".join("1" if parsed[n] == "knight" else "0" for n in names) if parsed else ""
        if (roles == gold) != score["correct"] or bool(roles) != (score["reward"] in (-0.5, 3)):
            raise ValueError(f"Role assignment and score disagree for {qid}")
        if score["reward"] == -1:
            # Count mentions exactly as the benchmark does. Name presence is a separate
            # diagnostic on the extracted answer. It never changes the original score.
            text = (answer or "").lower()
            mentioned = set(re.findall(r"\b\w+\b", text))
            omitted = any(n.lower() not in mentioned for n in names)
            expected_count = text.count("knight") + text.count("knave") == len(names)
            rejected += 1
            missing += omitted
            full_count += expected_count
            full_missing += expected_count and omitted
        items.append(dict(people=len(names), gold_roles=gold, predicted_roles=roles))
    lengths = [generations[q]["output_tokens"] for q in questions]
    return dict(
        arm=name,
        questions=len(items),
        scorable=sum(bool(r["predicted_roles"]) for r in items),
        correct=sum(row["correct"] for row in scores.values()),
        median_length=median(lengths),
        at_most_128_tokens=sum(n <= 128 for n in lengths),
        rejected_assignments=rejected,
        rejected_missing_name=missing,
        rejected_expected_role_count=full_count,
        rejected_expected_role_count_missing_name=full_missing,
        **shuffled_roles(items, "predicted"),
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
    scores, rows, dynamics, roles = {}, [], [], []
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
        if not math.isfinite(result["evaluation_seconds"]) or result["evaluation_seconds"] <= 0:
            raise ValueError(f"Invalid evaluation time for {name}")
        model = Path(manifest["model"]["path"])
        if name == "base":
            if result["training_seconds"] != 0:
                raise ValueError("Unexpected training time for the base")
            files = manifest["model"]["files"]
            if model != base or files["tokenizer.json"] != plan["tokenizer"] or weight_digest(files) != BASE_WEIGHTS:
                raise ValueError("Incorrect base evaluation")
        else:
            dest = root / name
            if model.parts[-3:] != (name, "resume", f"checkpoint-{STEPS}"):
                raise ValueError(f"Incorrect checkpoint for {name}")
            if json.loads((dest / "run.json").read_text()) != dict(env="kk", world_size=2, config=cfg):
                raise ValueError(f"Incorrect run recipe for {name}")
            receipt = json.loads((dest / "training.json").read_text())
            elapsed = receipt["training_seconds"]
            if not math.isfinite(elapsed) or elapsed <= 0 or elapsed != result["training_seconds"]:
                raise ValueError(f"Training time mismatch for {name}")
            original = receipt.get("original_policy_sha256")
            if original is not None and weight_digest(manifest["model"]["files"]) != original:
                raise ValueError(f"Rescored a different policy for {name}")
            dynamics.extend(training(name, json.loads((dest / "metrics.json").read_text()), plan))
        questions = {r["question_id"]: r for r in KnightsKnaves().test_rows(cfg)}
        row, scores[name] = audit(folder, cfg, questions, expected=5 * DEV_PER_SIZE)
        roles.append(role_checks(name, questions, scores[name], records(folder / "generations.jsonl")))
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
        ("roles", roles),
        ("training", dynamics),
        ("pairs", list(pairs(scores))),
        ("by-base-outcome", list(by_base_outcome(scores))),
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
