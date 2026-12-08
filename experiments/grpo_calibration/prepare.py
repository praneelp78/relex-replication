"""Prepare clean MATH splits and matched candidate recipes for optimizer tuning."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from relex_replication.data import DEFAULT_CONFIG, load_config, math_parquet, sha256_file

ARMS = ("adamw", "input-aware-muon")
PROMPTS = (8, 32)
RATES = (3e-7, 1e-6, 3e-6, 1e-5)
GENERATIONS = 8
PILOT_COMPLETIONS = 6400
CONFIRM_COMPLETIONS = 25600
DEV_SIZE = 512


def question(row):
    return " ".join(row["reward_model"]["ground_truth"]["question"].casefold().split())


def split_rows(base, out):
    train = pq.read_table(math_parquet(base, "train"))
    test_questions = {question(row) for row in pq.read_table(math_parquet(base, "test"), columns=["reward_model"]).to_pylist()}
    eligible = {}
    overlapping = duplicates = 0
    for row in train.to_pylist():
        key = question(row)
        if key in test_questions:
            overlapping += 1
        elif key in eligible:
            duplicates += 1
        else:
            eligible[key] = row
    ordered = sorted(eligible, key=lambda s: hashlib.sha256(s.encode()).digest())
    dev = [eligible[key] for key in ordered[:DEV_SIZE]]
    dev_keys = set(ordered[:DEV_SIZE])
    fit = [row for key, row in eligible.items() if key not in dev_keys]
    index = {"upstream_train_sha256": base["data"]["train"]["sha256"],
             "upstream_test_sha256": base["data"]["test"]["sha256"],
             "fit_source_indices": [r["extra_info"]["index"] for r in fit],
             "dev_source_indices": [r["extra_info"]["index"] for r in dev],
             "overlap_excluded": overlapping, "duplicates_excluded": duplicates}
    specs = {}
    for name, rows in (("fit", fit), ("dev", dev)):
        if name == "dev":
            # The upstream test loader expects positional indices in its input parquet.
            rows = [dict(row, extra_info=dict(row["extra_info"], index=i)) for i, row in enumerate(rows)]
        path = out / f"{name}.parquet"
        tmp = path.with_suffix(".tmp")
        pq.write_table(pa.Table.from_pylist(rows, schema=train.schema), tmp)
        tmp.replace(path)
        specs[name] = {"url": path.as_uri(), "rows": len(rows), "sha256": sha256_file(path)}
    (out / "split.json").write_text(json.dumps(index) + "\n")
    return specs


def recipe(base, fit, eval_set, prompts, rate, seed, budget):
    c = copy.deepcopy(base)
    per_step = prompts * GENERATIONS
    if budget % per_step:
        raise ValueError("Completion budget must contain whole optimizer updates")
    steps = budget // per_step
    milestones = (1280, 2560, budget) if budget == PILOT_COMPLETIONS else (6400, 12800, budget)
    if any(n % per_step for n in milestones):
        raise ValueError("Milestones must align across batch sizes")
    c["data"].update(train=fit, test=eval_set)
    c["training"].update(world_size=2, completions_per_update=per_step, record_checkpoint_time=True,
                         snapshot_steps=",".join(str(n // per_step) for n in milestones))
    c["training"]["grpo"].update(max_steps=steps, generation_batch_size=per_step, num_generations=GENERATIONS,
                                 learning_rate=rate, seed=seed, data_seed=seed, save_total_limit=2,
                                 save_steps=max(1, steps // 4))
    return c


def prepare(out, rates=RATES):
    out.mkdir(parents=True, exist_ok=True)
    base = load_config(DEFAULT_CONFIG)
    splits = split_rows(base, out)
    cells = []
    for arm in ARMS:
        for prompts in PROMPTS:
            for rate in rates:
                name = f"{arm}-p{prompts}-lr{rate:g}"
                cfg = recipe(base, splits["fit"], splits["dev"], prompts, rate, 1, PILOT_COMPLETIONS)
                (out / f"{name}.json").write_text(json.dumps(cfg, indent=2) + "\n")
                cells.append({"name": name, "arm": arm, "prompts": prompts, "lr": rate})
    manifest = {"pilot_completions": PILOT_COMPLETIONS, "generations": GENERATIONS, "data": splits,
                "dev_size": DEV_SIZE, "cells": cells}
    tmp = out / "pilot.partial"
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    tmp.replace(out / "pilot.json")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--add-lr", type=float, action="append", default=[], help="add the same rate for both optimizers")
    args = parser.parse_args()
    rates = sorted(set(RATES).union(args.add_lr))
    if any(not 0 < rate < float("inf") for rate in rates):
        parser.error("Learning rates must be positive and finite")
    manifest = prepare(args.output.resolve(), rates)
    print({name: spec["rows"] for name, spec in manifest["data"].items()}, len(manifest["cells"]), "pilot recipes")
