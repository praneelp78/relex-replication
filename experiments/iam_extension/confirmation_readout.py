"""Audit both full-batch arms from small files and score the prespecified paired comparisons."""

import argparse
import json
import math
from pathlib import Path

from experiments.iam_extension.clock import mfu, peak_tflops
from experiments.iam_extension.compare import audit
from experiments.iam_extension.confirmation import ARMS, CHECKPOINTS, PROMPTS, STEPS, frozen, read, recipe
from experiments.iam_extension.repair_readout import BASE_WEIGHTS, pairs, role_checks, training
from experiments.iam_extension.run import manifest
from experiments.knights_knaves_outcomes import write_table
from experiments.paired_results import records
from relex_replication.data import load_config
from relex_replication.envs import KnightsKnaves


def costs(name, rows, metrics, total_seconds, *, adamw=False):
    """Reconcile per-step clocks with the independent rollout log and timing of the training subprocess."""
    elapsed = 0
    for i, (r, m) in enumerate(zip(rows, metrics["log_history"], strict=True), 1):
        tokens = m["num_tokens"] - (metrics["log_history"][i - 2]["num_tokens"] if i > 1 else 0)
        if r["step"] != i or r["tokens"] != tokens or r["generated"] != 256 * m["completions/mean_length"]:
            raise ValueError(f"Mismatched update {i}")
        if any(r[k] != m[k] for k in ("reward", "reward_std", "grad_norm", "loss", "learning_rate")):
            raise ValueError("Training clocks disagree with probe")
        refresh = not adamw and (i - 1) % 16 == 0
        if r["refresh"] != refresh or r["ranks"] != 4 or not 0 < r["optimizer_seconds"] <= r["seconds"]:
            raise ValueError("Invalid timing or refresh phase")
        if not elapsed < r["elapsed"] <= total_seconds or not math.isfinite(total_seconds):
            raise ValueError("Invalid elapsed time")
        expected = mfu(tokens, 7568405504, r["seconds"], 4, peak_tflops(r["device"]))
        if not math.isclose(expected, r["mfu"]):
            raise ValueError("Unexpected MFU")
        elapsed = r["elapsed"]
    return dict(
        arm=name,
        training_seconds=total_seconds,
        h100_hours=total_seconds * 4 / 3600,
        tokens_per_second=sum(r["tokens"] for r in rows) / total_seconds,
        generated_per_second=sum(r["generated"] for r in rows) / total_seconds,
        useful_mfu=sum(r["mfu"] * r["seconds"] for r in rows) / total_seconds,
        optimizer_seconds=sum(r["optimizer_seconds"] for r in rows),
        refresh_seconds=sum(r["seconds"] for r in rows if r["refresh"]),
    )


def report(root, output):
    receipt = frozen(root)
    cfg = load_config(root / "eval-local.json", "kk")
    expected = recipe(receipt, "eval")
    expected["model"].update(id=cfg["model"]["id"], revision=None)
    if cfg != expected:
        raise ValueError("Evaluation recipe changed")
    questions = {q["question_id"]: q for q in KnightsKnaves().test_rows(cfg)}
    if set(questions) != set(receipt["evaluation"]) or set(questions).intersection(receipt["training"]):
        raise ValueError("Wrong confirmation puzzles")
    rows, roles, dynamics, timing, changes = [], [], [], [], []
    scores = {step: {} for step in CHECKPOINTS}
    for name in ARMS:
        dest = root / name
        record = read(dest / "training.json")
        if record["base"] != cfg["model"]["id"] or record["base_sha256"] != BASE_WEIGHTS:
            raise ValueError("Unexpected base")
        if read(dest / "run.json") != manifest(recipe(receipt, name)):
            raise ValueError("Training recipe changed")
        metrics = read(dest / "metrics.json")
        dynamics.extend(training(name, metrics, receipt, prompts=PROMPTS, steps=STEPS, split_at=32))
        clock = [json.loads(s) for s in (dest / "timing.jsonl").read_text().splitlines()]
        timing.append(costs(name, clock, metrics, record["training_seconds"]))
        for step, subdir in CHECKPOINTS.items():
            folder = root / "dev" / name / f"raw-{step}"
            evaluation = read(folder / "evaluation.json")
            policy = evaluation["model"]
            if (
                not evaluation.get("disable_custom_all_reduce")
                or policy["files"] != record["files"][str(step)]
                or Path(policy["path"]).parts[-3:] != (name, *Path(subdir).parts)
            ):
                raise ValueError(f"Incorrect policy for {name} at {step}")
            row, answers = audit(folder, cfg, questions, expected=900)
            scores[step][name] = answers
            seconds = read(folder / "duration.json")["seconds"]
            if not math.isfinite(seconds) or seconds <= 0:
                raise ValueError("Invalid evaluation time")
            rows.append(dict(row, checkpoint=step, evaluation_seconds=seconds))
            roles.append(
                dict(role_checks(name, questions, answers, records(folder / "generations.jsonl")), checkpoint=step)
            )
        comparison = {f"{name}-{step}": s[name] for step, s in scores.items()}
        changes.append(dict(outcome="within_arm", **next(pairs(comparison))))
    for step, answers in scores.items():
        changes.append(dict(outcome="primary_100" if step == STEPS else "secondary_32", **next(pairs(answers))))
    rewards = [
        dict(question_id=q, **{f"{name}_{step}": s[q]["reward"] for step, a in scores.items() for name, s in a.items()})
        for q in questions
    ]
    output.mkdir(parents=True, exist_ok=False)
    for label, table in (
        ("scores", rows),
        ("pairs", changes),
        ("roles", roles),
        ("training", dynamics),
        ("costs", timing),
        ("rewards", rewards),
    ):
        write_table(output / f"{label}.tsv", table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report(args.root, args.output)
