"""Qwen3-8B G × learning-rate screen using only the training split of Knights and Knaves."""

import argparse
import json
import math
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from transformers import AutoTokenizer

from experiments.iam_extension import confirmation
from experiments.iam_extension.compare import audit, weight_digest
from experiments.iam_extension.confirmation import frozen, policy_files, read
from experiments.iam_extension.confirmation_readout import costs
from experiments.iam_extension.run import launch, manifest
from experiments.iam_extension.sweep import write_json
from experiments.knights_knaves_grid import paired_counts
from experiments.knights_knaves_outcomes import write_table
from relex_replication.data import load_config, sha256_file
from relex_replication.envs import KnightsKnaves

GROUPS = (4, 8, 16)
RATES = (5e-6, 1e-5, 2e-5)
ARMS = ("iam", "adamw")
STEPS = 50
BATCH = 256
SAVES = {25: "trajectory/global_step_25", 50: "resume/checkpoint-50"}
CELLS = {f"g{g}-lr{lr:g}": (g, lr) for g in GROUPS for lr in RATES}


def recipe(plan, arm, group, rate):
    if arm not in ARMS or group not in GROUPS or rate not in RATES:
        raise ValueError("Unknown screen cell")
    cfg = confirmation.recipe(plan, "iam")
    train = cfg["training"]
    train["snapshot_steps"] = "25"
    train["grpo"].update(max_steps=STEPS, save_steps=STEPS, num_generations=group, learning_rate=rate)
    if arm == "adamw":
        del train["input_aware_muon"]
        train["adamw_cpu_state"] = True
    return cfg


def token_plan(plan, base):
    """Use one precommitted prompt stream. At G=4 all 3,200 prompts are consumed."""
    cfg = recipe(plan, "iam", 8, 1e-5)
    rows = KnightsKnaves().rows(cfg, "train")
    order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(1)).tolist()
    fit = [rows[i] for i in order[:3200]]
    ids = [r["question_id"] for r in fit]
    if ids != plan["training"] or set(ids).intersection(plan["evaluation"] + plan["screen_dev"]):
        raise ValueError("Changed training order or overlapping evaluation set")
    if sha256_file(base / "tokenizer.json") != plan["tokenizer"]:
        raise ValueError("Tokenizer differs")
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    lengths = list(map(len, tokenizer([r["prompt"] for r in fit], add_special_tokens=False)["input_ids"]))
    totals = {}
    for g in GROUPS:
        n = BATCH // g
        totals[g] = [g * sum(lengths[j : j + n]) for j in range(0, STEPS * n, n)]
    if totals[8] != plan["prompt_tokens"][:STEPS]:
        raise ValueError("Control prompt totals differ")
    return totals


def verify(dest, cfg, totals, arm, seconds):
    if read(dest / "run.json") != manifest(cfg):
        raise ValueError("Training identity changed")
    state = read(dest / "trainer_state.json")
    rows = [json.loads(line) for line in (dest / "timing.jsonl").read_text().splitlines()]
    history = [r for r in state["log_history"] if "reward" in r]
    if state["global_step"] != STEPS or len(history) != STEPS or len(rows) != STEPS:
        raise ValueError("Incomplete screen")
    for row, expected in zip(rows, totals, strict=True):
        if (
            row["tokens"] - row["generated"] != expected
            or row["learning_rate"] != cfg["training"]["grpo"]["learning_rate"]
        ):
            raise ValueError("Wrong prompts or learning rate")
    result = costs(arm, rows, {"log_history": history}, seconds, adamw=arm == "adamw")
    result.update(
        generated=sum(r["generated"] for r in rows),
        last10_reward=sum(r["reward"] for r in rows[-10:]) / 10,
        last10_uniform=sum(r["frac_reward_zero_std"] for r in history[-10:]) / 10,
    )
    return result


def fresh_output(dest, local, base, cfg):
    # Trainer owns the creation of resume/ and trajectory/. Precreating either
    # under its output directory trips the fresh-run overwrite guard.
    for directory in (dest, local):
        directory.mkdir(parents=True, exist_ok=False)
        (directory / "base_model").symlink_to(base.resolve(), target_is_directory=True)
        write_json(directory / "run.json", manifest(cfg))
    for name in ("trajectory", "resume"):
        (dest / name).symlink_to(local.resolve() / name, target_is_directory=True)


def run(root, base, scratch, cell, arm):
    plan = frozen(root)
    if weight_digest(policy_files(base)) != plan["base_weights"]:
        raise ValueError("Incorrect base policy")
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3").split(",")
    if len(set(devices)) != 4 or len(devices) != 4 or torch.cuda.device_count() != 4:
        raise ValueError("Expected four GPUs")
    group, rate = CELLS[cell]
    cfg = recipe(plan, arm, group, rate)
    totals = token_plan(plan, base)[group]
    folder = root / cell
    dest = folder / arm
    record = dest / "training.json"
    if not record.exists():
        scratch.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(scratch).free < 42 * 2**30:
            raise ValueError("Insufficient space for two BF16 exports")
        local = scratch / cell / arm
        fresh_output(dest, local, base, cfg)
        write_json(dest / "recipe.json", dict(envs=dict(kk=cfg)))
        write_table(dest / "prompts.tsv", [dict(step=i, prompt_tokens=n) for i, n in enumerate(totals, 1)])
        spec = dict(
            size="8b",
            start=0,
            end=STEPS,
            horizon=STEPS,
            output=str(local),
            config=str(dest / "recipe.json"),
            prompts=str(dest / "prompts.tsv"),
            timing=str(dest / "timing.jsonl"),
            share=True,
            gram=0,
            master=0,
            optimizer="adamw" if arm == "adamw" else "input-aware-muon",
        )
        write_json(dest / "spec.json", spec)
        start = time.monotonic()
        launch(dest / "spec.json")
        seconds = time.monotonic() - start
        shutil.copyfile(dest / SAVES[50] / "trainer_state.json", dest / "trainer_state.json")
        verify(dest, cfg, totals, arm, seconds)
        files = {str(k): policy_files(dest / path) for k, path in SAVES.items()}
        for item in files.values():
            weight_digest(item)
        write_json(record, dict(seconds=seconds, files=files, prompts=totals, base=plan["base_weights"]))
    saved = read(record)
    verify(dest, cfg, totals, arm, saved["seconds"])
    evaluation = confirmation.recipe(plan, "eval")
    evaluation["model"].update(id=str(base), revision=None)
    write_json(folder / "eval-local.json", dict(envs=dict(kk=evaluation)))
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = []
        for index, (step, subdir) in enumerate(SAVES.items()):
            model = dest / subdir
            files = saved["files"][str(step)]
            if files != policy_files(model):
                raise ValueError("Changed export")
            pair = devices[2 * index : 2 * index + 2]
            pending.append(pool.submit(confirmation.score, folder, arm, step, pair, files, model=model))
        for future in pending:
            future.result()


def adjust_comparisons(contrasts):
    """Apply Holm to the complete family of exact paired tests at update 50."""
    primary = [r for r in contrasts if r["step"] == STEPS and r["cell"] != "g8-lr1e-05"]
    if len(primary) != len(ARMS) * (len(CELLS) - 1):
        return
    for row in primary:
        wins, losses = row["repairs"], row["regressions"]
        n = wins + losses
        tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1))
        row["p_exact"] = min(1.0, 2 * tail / (1 << n))
    previous = 0.0
    for i, row in enumerate(sorted(primary, key=lambda r: r["p_exact"])):
        previous = max(previous, min(1.0, row["p_exact"] * (len(primary) - i)))
        row["p_holm"] = previous
    for row in contrasts:
        row.setdefault("p_exact", None)
        row.setdefault("p_holm", None)


def report(root, base, output):
    plan = frozen(root)
    totals = token_plan(plan, base)
    results, answers = [], {}
    for cell, (group, rate) in CELLS.items():
        for arm in ARMS:
            dest = root / cell / arm
            if not (dest / "training.json").exists():
                continue
            saved = read(dest / "training.json")
            cfg = recipe(plan, arm, group, rate)
            timing = verify(dest, cfg, totals[group], arm, saved["seconds"])
            evaluation = load_config(dest.parent / "eval-local.json", "kk")
            expected = confirmation.recipe(plan, "eval")
            expected["model"].update(id=evaluation["model"]["id"], revision=None)
            if evaluation != expected or saved["base"] != plan["base_weights"]:
                raise ValueError("Evaluation recipe mismatch")
            puzzles = {r["question_id"]: r for r in KnightsKnaves().test_rows(evaluation)}
            for step in SAVES:
                path = dest.parent / "dev" / arm / f"raw-{step}"
                if not (path / "summary.json").exists():
                    continue
                row, scores = audit(path, evaluation, puzzles, expected=900)
                if row["model_sha256"] != weight_digest(saved["files"][str(step)]):
                    raise ValueError("Evaluation weights differ")
                answers[arm, step, cell] = scores
                results.append(dict(cell=cell, g=group, lr=rate, step=step, **(row | timing)))
    output.mkdir(exist_ok=True, parents=True)
    print(len(results), "of", len(ARMS) * len(CELLS) * len(SAVES), "scores verified")
    if results:
        write_table(output / "scores.tsv", results)
    contrasts = []
    for (arm, step, cell), scores in answers.items():
        ref = answers.get((arm, step, "g8-lr1e-05"))
        if ref is not None:
            contrasts.append(dict(arm=arm, step=step, cell=cell, **paired_counts(scores, ref)))
    if contrasts:
        adjust_comparisons(contrasts)
        write_table(output / "vs-control.tsv", contrasts)
    for arm in ARMS:
        final = [r for r in results if r["arm"] == arm and r["step"] == STEPS]
        if len(final) == len(CELLS):
            best = max(r["correct"] for r in final)
            print(arm, "best observed at 50", [r["cell"] for r in final if r["correct"] == best], best, "/ 900")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("base", type=Path)
    mode = parser.add_subparsers(dest="mode", required=True)
    job = mode.add_parser("run")
    job.add_argument("scratch", type=Path)
    job.add_argument("cell", choices=CELLS)
    job.add_argument("arm", choices=ARMS)
    summary = mode.add_parser("report")
    summary.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.mode == "run":
        run(args.root.resolve(), args.base.resolve(), args.scratch.resolve(), args.cell, args.arm)
    else:
        report(args.root, args.base, args.output)
