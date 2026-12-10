"""Run a two-GPU MATH tuning or confirmation cell and save its learning curve."""
import argparse
import csv
import json
import math
import subprocess
import tempfile
import sys
from pathlib import Path

from relex_replication.data import DEFAULT_CONFIG, load_config, read_jsonl
from relex_replication.train import parse_steps
from .prepare import ARMS, CONFIRM_COMPLETIONS, DEV_SIZE, PILOT_COMPLETIONS, PROMPTS, RATES, recipe


def check_training_run(receipt, cfg, arm):
    # The trainer adds the optimizer to run.json, while the evaluator sees only
    # the shared recipe. Identical LR/batch configurations cannot identify an arm.
    training = dict(cfg["training"])
    if arm == "input-aware-muon":
        training["input_aware_muon"] = {"damping": 1e-3, "refresh": 16}
    expected = dict(config=dict(cfg, training=training), env="math", world_size=2)
    if json.loads(receipt.read_text()) != expected:
        raise ValueError(f"Training identity disagrees with {arm} recipe in {receipt}")


def verified_score(directory, expected):
    scores = read_jsonl(directory / "scores.jsonl")
    if {x["question_id"] for x in scores} != set(range(expected)) or len(scores) != expected:
        raise ValueError(f"Incomplete score file {directory}")
    n = sum(int(x["correct"]) for x in scores)
    summary = json.loads((directory / "summary.json").read_text())
    if (summary["questions"], summary["correct"]) != (expected, n):
        raise ValueError(f"Score totals disagree in {directory}")
    return n


def select(plan, evidence):
    manifest = json.loads((plan / "pilot.json").read_text())
    base = load_config(DEFAULT_CONFIG)
    ranking = []
    for cell in manifest["cells"]:
        cfg = json.loads((plan / (cell["name"] + ".json")).read_text())
        expected = recipe(base, manifest["data"]["fit"], manifest["data"]["dev"], cell["prompts"],
                          cell["lr"], 1, PILOT_COMPLETIONS)
        if cfg != expected or cell["name"] != f"{cell['arm']}-p{cell['prompts']}-lr{cell['lr']:g}":
            raise ValueError(f"Pilot recipe disagrees with manifest for {cell['name']}")
        check_training_run(evidence / cell["name"] / "run.json", cfg, cell["arm"])
        step = cfg["training"]["grpo"]["max_steps"]
        path = evidence / cell["name"] / f"step-{step}"
        score = verified_score(path, DEV_SIZE)
        evaluated = json.loads((path / "evaluation.json").read_text())
        checkpoint = Path(evaluated["model"]["path"])
        if (evaluated["config"] != cfg or evaluated["env"] != "math"
                or checkpoint.parts[-3:] != (cell["name"], "trajectory", f"global_step_{step}")):
            raise ValueError(f"Evaluation belongs to another pilot: {path}")
        ranking.append(dict(cell, correct=score))
    rates = {c["lr"] for c in ranking}
    expected_cells = len(ARMS) * len(PROMPTS) * len(rates)
    if (not rates.issuperset(RATES) or len(ranking) != expected_cells
            or len({c["name"] for c in ranking}) != expected_cells):
        raise ValueError("Incomplete pilot grid")
    winners = []
    for arm in ARMS:
        for prompts in PROMPTS:
            candidates = [c for c in ranking if (c["arm"], c["prompts"]) == (arm, prompts)]
            if {c["lr"] for c in candidates} != rates:
                raise ValueError(f"Incomplete LR search for {arm}, {prompts} prompts")
            best = max(candidates, key=lambda c: (c["correct"], -c["lr"]))
            winners.append(best)
    boundary = [c["name"] for c in winners if c["lr"] in (min(rates), max(rates))]
    if boundary:
        raise ValueError(f"Extend the matched pilot LR grid before confirmation: {', '.join(boundary)}")

    confirm_cells = []
    for best in winners:
        for seed in (2, 3):
            name = f"confirm-{best['name']}-s{seed}"
            cfg = recipe(base, manifest["data"]["fit"], base["data"]["test"], best["prompts"],
                         best["lr"], seed, CONFIRM_COMPLETIONS)
            (plan / f"{name}.json").write_text(json.dumps(cfg, indent=2) + "\n")
            confirm_cells.append(dict(name=name, arm=best["arm"], prompts=best["prompts"], lr=best["lr"], seed=seed))
    result = {"ranking": ranking, "winners": winners, "cells": confirm_cells}
    tmp = plan / "confirm.partial"
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    tmp.replace(plan / "confirm.json")


def run(plan, evidence, scratch, phase, name):
    manifest = json.loads((plan / f"{phase}.json").read_text())
    cell = next(c for c in manifest["cells"] if c["name"] == name)
    path = plan / f"{name}.json"
    cfg = json.loads(path.read_text())
    if cfg["training"].get("record_checkpoint_time") is not True:
        raise ValueError(f"Missing checkpoint timing in {path}")
    steps = cfg["training"]["grpo"]["max_steps"]
    expected = cfg["data"]["test"]["rows"]
    run_dir = scratch / name
    saved = run_dir / "resume"
    final = saved / f"checkpoint-{steps}" / "trainer_state.json"
    out = evidence / name
    out.mkdir(parents=True, exist_ok=True)
    clock = run_dir / "checkpoint-times"
    checkpoints = sorted((p for p in saved.glob("checkpoint-*") if (p / "trainer_state.json").is_file()
                          and (p / "optimizer.pt").is_file() and (p / "scheduler.pt").is_file()
                          and (clock / (p.name.split("-")[1] + ".json")).is_file()),
                         key=lambda p: int(p.name.split("-")[1]))
    if not (final.is_file() and (clock / f"{steps}.json").is_file()):
        if not checkpoints and (run_dir / "run.json").is_file():
            # An interruption before the first complete save can leave a trajectory.
            # Preserve that attempt before letting the trainer initialize a fresh path.
            attempts = scratch / "interrupted"
            attempts.mkdir(exist_ok=True)
            dest = Path(tempfile.mkdtemp(prefix=f"{name}-", dir=attempts))
            run_dir.rename(dest / "run")

        cmd = ["accelerate", "launch", "--multi_gpu", "--num_processes", "2", "--num_machines", "1",
               "--main_process_port", "0", "--mixed_precision", "bf16", "--dynamo_backend", "no",
               "-m", "relex_replication.train", "--config", str(path), "--optimizer", cell["arm"],
               "--disable-vllm-custom-all-reduce", "--output", str(run_dir)]
        if checkpoints:
            cmd.extend(["--resume", str(checkpoints[-1])])
        subprocess.run(cmd, check=True)
    check_training_run(run_dir / "run.json", cfg, cell["arm"])
    (out / "run.json").write_bytes((run_dir / "run.json").read_bytes())
    state = json.loads(final.read_text())
    train = [r for r in state["log_history"] if "grad_norm" in r]
    if [r["step"] for r in train] != list(range(1, steps + 1)):
        raise ValueError("Incomplete training history")
    (out / "history.json").write_text(json.dumps(train, allow_nan=False) + "\n")
    per_step = cfg["training"]["completions_per_update"]
    sample_tokens = 0
    milestones = []
    snapshot_steps = parse_steps(cfg["training"]["snapshot_steps"])
    for row in train:
        # TRL logs the global mean of integer completion lengths for this single generation batch.
        length = row["completions/mean_length"] * per_step
        if not math.isclose(length, round(length), rel_tol=0., abs_tol=1e-3):
            raise ValueError(f"Completion token count is inconsistent at update {row['step']}")
        sample_tokens += round(length)
        step = row["step"]
        if step not in snapshot_steps:
            continue
        seconds = json.loads((run_dir / "checkpoint-times" / f"{step}.json").read_text())
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError(f"Invalid training duration at update {step}")
        target = out / f"step-{step}"
        subprocess.run([sys.executable, "-m", "relex_replication.evaluate", "--config", str(path),
                        "--model", str(run_dir / "trajectory" / f"global_step_{step}"), "--output", str(target)],
                       check=True)
        correct = verified_score(target, expected)
        milestones.append([step, step * per_step, sample_tokens, 2 * seconds / 3600, correct, expected, correct / expected])
    with (out / "curve.tmp").open("w", newline="") as stream:
        w = csv.writer(stream, delimiter="\t", lineterminator="\n")
        w.writerow(["steps", "completions", "generated_tokens", "training_gpu_hours", "correct", "questions", "accuracy"])
        w.writerows(milestones)
    (out / "curve.tmp").replace(out / "curve.tsv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("pilot", "select", "confirm"))
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--cell")
    args = parser.parse_args()
    if args.phase == "select":
        select(args.plan.resolve(), args.evidence.resolve())
    elif not args.cell or not args.scratch:
        parser.error("Training requires --cell and --scratch")
    else:
        run(args.plan.resolve(), args.evidence.resolve(), args.scratch.resolve(), args.phase, args.cell)
