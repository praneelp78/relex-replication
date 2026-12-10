"""Verify all Figure 4 terminal evaluations and summarize validation loss across seeds."""
import argparse
import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

UPSTREAM_REVISION = "3558304a0a3e97c616ec3dfedae155fb6b937ba7"
PARAMETERS = {"lr": "opt.peak_lr", "b1": "opt.b1", "b2": "opt.b2", "t2": "opt.t2"}
FLAGS = ("nonfinite_training", "post_warmup_above_uniform", "finite_validation_above_uniform")


def diagnostics(folder, trial, result):
    config = json.loads((folder / "config.json").read_text())
    expected = {"seed": trial["seed"], "opt.batch_size": trial["batch"], "model.T": 512,
                "opt.optimizer": "adamw", "num_tokens_train": 598310400, "num_tokens_valid": 20000000,
                PARAMETERS[trial["axis"]]: trial["value"]}
    if any(config[k] != v for k, v in expected.items()):
        raise ValueError(f"Resolved training configuration disagrees with manifest in {folder}")
    if config["opt.microbatch_size"] * config["opt.grad_acc_steps"] != trial["batch"]:
        raise ValueError(f"Incorrect effective batch in {folder}")

    history = [json.loads(line) for line in (folder / "history.jsonl").read_text().splitlines()]
    steps = result["steps"]
    if not history or history[-1] != {"step": steps, "eval_loss": result["eval_loss"]}:
        raise ValueError(f"Terminal evaluation disagrees with training log in {folder}")
    tokens = trial["batch"] * config["model.T"]
    window = math.ceil(config["log_every_tokens"] / tokens)
    train = history[:-1]
    if ([row["step"] for row in train] != list(range(window, steps + 1, window))
            or any(row["train_tokens_seen"] != row["step"] * tokens for row in train)):
        raise ValueError(f"Missing or inconsistent training windows in {folder}")

    # Losses average full logging windows. Exclude a window that straddles warmup.
    warmup = int(config["opt.warmup_frac"] * steps)
    uniform = math.log(config["model.V"])
    losses = [row["train_loss"] for row in train]
    late = [row["train_loss"] for row in train if row["step"] - window >= warmup]
    return {
        "nonfinite_training": any(x is None or not math.isfinite(x) for x in losses),
        "post_warmup_above_uniform": any(x is not None and math.isfinite(x) and x > uniform for x in late),
        "finite_validation_above_uniform": result["eval_loss"] is not None and result["eval_loss"] > uniform,
    }


def readout(root, csv_path, trial_csv=None):
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["upstream"] != UPSTREAM_REVISION:
        raise ValueError("Unexpected Figure 4 source revision")
    trials = manifest["trials"]
    ids = {trial["id"] for trial in trials}
    if len(ids) != 1820 or len(trials) != 1820:
        raise ValueError("Incomplete Figure 4 manifest")
    values = defaultdict(list)
    counts = defaultdict(Counter)
    records = []
    diverged = 0
    complete = 0
    for trial in trials:
        artifact = root / "trials" / trial["id"] / "result.json"
        if not artifact.exists():
            continue
        result = json.loads(artifact.read_text())
        if result["upstream"] != manifest["upstream"] or result["steps"] != 598310400 // (512 * trial["batch"]):
            raise ValueError(f"Incorrect training horizon or revision in {artifact}")
        loss = result["eval_loss"]
        if loss is None and result["status"] == "diverged":
            diverged += 1
        elif loss is not None and math.isfinite(loss) and result["status"] == "complete":
            complete += 1
        else:
            raise ValueError(f"Invalid evaluation in {artifact}")
        flags = diagnostics(artifact.parent, trial, result)
        key = trial["axis"], trial["batch"], trial["value"]
        values[key].append(loss)
        counts[key].update(flags)
        records.append([trial["id"], *key, trial["seed"], result["status"], loss, *(int(flags[f]) for f in FLAGS)])
    print(json.dumps({"expected": len(trials), "finite": complete, "diverged": diverged,
                      "pending": len(trials) - complete - diverged,
                      "diagnostics": {f: sum(c[f] for c in counts.values()) for f in FLAGS}}))
    if trial_csv:
        with trial_csv.open("w", newline="") as out:
            rows = csv.writer(out)
            rows.writerow(["id", "axis", "batch", "value", "seed", "status", "eval_loss", *FLAGS])
            rows.writerows(records)
    if csv_path:
        with csv_path.open("w", newline="") as out:
            rows = csv.writer(out)
            rows.writerow(["axis", "batch", "value", "evaluated_seeds", "diverged_seeds",
                           "finite_mean_loss", "finite_sd", *FLAGS])
            for key, losses in sorted(values.items()):
                finite = [x for x in losses if x is not None]
                rows.writerow([*key, len(losses), len(losses) - len(finite),
                               statistics.mean(finite) if finite else "",
                               statistics.stdev(finite) if len(finite) > 1 else "",
                               *(int(counts[key][f]) for f in FLAGS)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--trial-csv", type=Path)
    args = parser.parse_args()
    readout(args.root, args.csv, args.trial_csv)
