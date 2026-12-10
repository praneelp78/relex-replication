"""Check how well training loss ranks three peak learning rates in the Figure 4 sweep."""
import argparse
import math
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import mean

from experiments.paper_batch_size.calibrate import TRAIN_TOKENS, UPSTREAM_REVISION
from experiments.paper_batch_size.moment_diagnostics import load, windows, write_table
from experiments.paper_batch_size.readout import diagnostics

BATCHES = (4, 16, 64, 256, 1024, 4096)
RATES = (0.00161, 0.00245, 0.00372)
WINDOW = 25_000_000


def best(losses):
    minimum = min(losses.values())
    winners = [rate for rate, loss in losses.items() if loss == minimum]
    if len(winners) != 1:
        raise ValueError(f"Tied learning rates in {losses}")
    return winners[0]


def matched_runs(root, trials, batch, seed):
    configs, validation, curves = [], {}, {}
    steps = TRAIN_TOKENS // (512 * batch)
    for index, rate in enumerate(RATES, start=5):
        name = f"lr-b{batch}-v{index}-s{seed}"
        trial = trials[name]
        folder = root / "trials" / name
        result = load(folder / "result.json")
        config = load(folder / "config.json")
        if (trial["axis"], trial["index"], trial["batch"], trial["seed"], trial["value"]) != (
                "lr", index, batch, seed, rate):
            raise ValueError(f"Unexpected manifest entry for {name}")
        if (result["upstream"] != UPSTREAM_REVISION or result["steps"] != steps
                or result["status"] != "complete" or not math.isfinite(result["eval_loss"])
                or diagnostics(folder, trial, result)["nonfinite_training"]):
            raise ValueError(f"Invalid run for {name}")
        del config["opt.peak_lr"]
        configs.append(config)
        validation[rate] = result["eval_loss"]
        curves[rate] = windows(folder / "history.jsonl")
    if (any(c != configs[0] for c in configs[1:]) or configs[0]["opt.warmup_frac"] != 0.05
            or configs[0]["opt.t2"] != 10_000_000):
        raise ValueError(f"Unmatched configuration at batch {batch}, seed {seed}")
    return validation, curves


def training_windows(curves):
    # Assign each logged mean to the bin where its last token falls.
    bins = defaultdict(list)
    start = 0
    for entries in zip(*curves.values(), strict=True):
        end = entries[0][0]
        if end <= start or any(token != end for token, _ in entries):
            raise ValueError(f"Misaligned training logs at {end} tokens")
        bins[(end - 1) // WINDOW].append((start, end, entries))
        start = end
    if set(bins) != set(range(math.ceil(TRAIN_TOKENS / WINDOW))):
        raise ValueError("Incomplete training curve")
    for index, rows in bins.items():
        first, last = rows[0][0], rows[-1][1]
        losses = {rate: math.fsum((b - a) * entries[i][1] for a, b, entries in rows) / (last - first)
                  for i, rate in enumerate(curves)}
        yield index, first, last, losses


def compare(root, output):
    manifest = load(root / "manifest.json")
    trials = {t["id"]: t for t in manifest["trials"]}
    if manifest["upstream"] != UPSTREAM_REVISION or len(trials) != len(manifest["trials"]):
        raise ValueError("Unexpected revision or duplicate trial IDs")
    endpoints, traces = [], []
    by_window = defaultdict(list)
    for batch in BATCHES:
        for seed in range(5):
            validation, curves = matched_runs(root, trials, batch, seed)
            winner = best(validation)
            endpoints.append(dict(batch=batch, seed=seed, steps=TRAIN_TOKENS // (512 * batch),
                                  **{f"validation_{lr}": loss for lr, loss in validation.items()},
                                  best_lr=winner, high_minus_middle=validation[RATES[2]] - validation[RATES[1]]))
            for index, start, end, losses in training_windows(curves):
                chosen = best(losses)
                row = dict(batch=batch, seed=seed, window=index + 1, start_tokens=start, end_tokens=end,
                           **{f"train_{lr}": loss for lr, loss in losses.items()},
                           chosen_lr=chosen, best_lr=winner, excess_validation=validation[chosen] - validation[winner])
                traces.append(row)
                by_window[index].append(row)

    agreement = [dict(window=i + 1, nominal_end_millions=min((i + 1) * WINDOW, TRAIN_TOKENS) / 1e6,
                      matches=sum(r["chosen_lr"] == r["best_lr"] for r in rows),
                      **{f"chose_{lr}": sum(r["chosen_lr"] == lr for r in rows) for lr in RATES},
                      mean_excess_validation=mean(r["excess_validation"] for r in rows))
                 for i, rows in by_window.items()]
    output.mkdir(parents=True, exist_ok=True)
    write_table(output / "paired-seeds.tsv", endpoints)
    write_table(output / "training-windows.tsv", traces)
    write_table(output / "by-window.tsv", agreement)
    subprocess.run(["kuva", "strip", str(output / "paired-seeds.tsv"), "--group-col", "batch",
                    "--value-col", "high_minus_middle", "--swarm", "--point-size", "5", "--color", "#126a82",
                    "--x-label", "Sequences per update", "--y-label", "Change in loss (nats/token)",
                    "--title", "Does raising the peak learning rate improve validation loss?",
                    "--subtitle", "Loss at 0.00372 minus loss at 0.00245   |   Each dot is one seed   |   Lower is better",
                    "--width", "830", "--height", "403", "-o", str(output / "validation.svg")], check=True)
    subprocess.run(["kuva", "line", str(output / "by-window.tsv"), "--x", "nominal_end_millions", "--y", "matches",
                    "--color", "#126a82", "--stroke-width", "3", "--y-min", "0", "--y-max", "32",
                    "--y-tick-step", "5", "--x-min", "0", "--x-max", "600",
                    "--x-label", "Training tokens at the end of each window (millions)",
                    "--y-label", "Correct selections out of 30",
                    "--title", "When does training loss identify the best peak learning rate?",
                    "--subtitle", "Three rates per batch and seed   |   Each window is scored against final validation loss",
                    "--width", "830", "--height", "365", "-o", str(output / "agreement.svg")], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    compare(args.root, args.output)
