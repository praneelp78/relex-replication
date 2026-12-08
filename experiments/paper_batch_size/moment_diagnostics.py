"""Compare the two central second-moment settings of Figure 4 on matched data."""
import argparse
import csv
import json
import math
import subprocess
from collections import defaultdict
from pathlib import Path

from experiments.paper_batch_size.calibrate import TRAIN_TOKENS, UPSTREAM_REVISION


def load(path):
    return json.loads(path.read_text())


def write_table(path, rows):
    with path.open("w", newline="") as stream:
        table = csv.DictWriter(stream, fieldnames=rows[0], delimiter="\t", lineterminator="\n")
        table.writeheader()
        table.writerows(rows)


def windows(path):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    return [(int(r["train_tokens_seen"]), r["train_loss"]) for r in records if "train_loss" in r]


def paired_curves(fixed, scaled, batch):
    # Upstream logs a mean over the updates since the previous log entry.
    # Group whole entries by the token where they end; preserve their actual weights.
    buckets = defaultdict(list)
    last = 0
    for (end, loss), (other_end, other_loss) in zip(windows(fixed), windows(scaled), strict=True):
        if end != other_end or end <= last:
            raise ValueError(f"Training windows disagree at batch {batch}, token {end}")
        if loss is None or other_loss is None:
            raise ValueError(f"Nonfinite logged training loss at batch {batch}, token {end}")
        buckets[(end - 1) // 25_000_000].append((end - last, loss - other_loss, end))
        last = end
    if not buckets:
        raise ValueError(f"No training windows for batch {batch}")
    return [dict(batch=f"Batch {batch}", end_tokens=rows[-1][2], end_million_tokens=rows[-1][2] / 1e6,
                 logged_tokens=sum(r[0] for r in rows),
                 excess_training_loss=sum(n * diff for n, diff, _ in rows) / sum(r[0] for r in rows))
            for rows in buckets.values()]


def compare(root, seed, output):
    manifest = load(root / "manifest.json")
    if manifest["upstream"] != UPSTREAM_REVISION:
        raise ValueError("Unexpected upstream revision")
    pairs = defaultdict(dict)
    for trial in manifest["trials"]:
        if trial["axis"] in ("b2", "t2") and trial["index"] == 6 and trial["seed"] == seed:
            pairs[trial["batch"]][trial["axis"]] = root / "trials" / trial["id"]
    if len(pairs) != 7 or any(set(p) != {"b2", "t2"} for p in pairs.values()):
        raise ValueError("Missing central settings in the Figure 4 manifest")

    summary, curves, single_sequence = [], [], []
    for batch, pair in sorted(pairs.items()):
        fixed, scaled = pair["b2"], pair["t2"]
        if not all((p / "result.json").exists() for p in (fixed, scaled)):
            continue
        beta, half_life = (load(p / "config.json") for p in (fixed, scaled))
        changed = {key for key in beta.keys() | half_life.keys() if beta.get(key) != half_life.get(key)}
        if changed - {"opt.b2", "opt.t2"}:
            raise ValueError(f"Additional configuration differences at batch size {batch}")
        if (beta["opt.b2"], half_life["opt.t2"], beta["seed"], beta["opt.batch_size"]) != (0.96946, 3162278, seed, batch):
            raise ValueError(f"Unexpected pair at batch size {batch}")
        steps = TRAIN_TOKENS // (batch * beta["model.T"])
        results = [load(p / "result.json") for p in (fixed, scaled)]
        for result in results:
            if result["upstream"] != UPSTREAM_REVISION or result["steps"] != steps:
                raise ValueError(f"Incomplete or mismatched final evaluation at batch {batch}")
            loss = result["eval_loss"]
            if result["status"] != ("diverged" if loss is None else "complete") or (loss is not None and not math.isfinite(loss)):
                raise ValueError(f"Invalid terminal result at batch {batch}")
        left, right = (r["eval_loss"] for r in results)
        gap = None if left is None or right is None else left - right
        summary.append(dict(seed=seed, batch=batch, steps=steps, fixed_beta2=beta["opt.b2"],
                            implied_half_life_tokens=beta["opt.t2"], fixed_half_life_tokens=half_life["opt.t2"],
                            implied_beta2=half_life["opt.b2"], fixed_beta2_status=results[0]["status"],
                            fixed_half_life_status=results[1]["status"], fixed_beta2_eval_loss=left,
                            fixed_half_life_eval_loss=right, excess_eval_loss=gap))
        if gap is not None:
            fixed_log, scaled_log = fixed / "history.jsonl", scaled / "history.jsonl"
            differences = paired_curves(fixed_log, scaled_log, batch)
            if batch == 1:
                # The batch-one spike needs its own scale. Retain the original logging resolution.
                for label, path in (("Fixed β₂", fixed_log), ("3.16M-token half-life", scaled_log)):
                    for end, loss in windows(path):
                        single_sequence.append(dict(end_million_tokens=end / 1e6, setting=label, training_loss=loss))
            else:
                curves.extend(differences)
    if not summary:
        raise ValueError(f"No completed pairs for seed {seed}")
    output.mkdir(exist_ok=True, parents=True)
    endpoints = output / "second-moment-pairs.tsv"
    write_table(endpoints, summary)
    if all(row["excess_eval_loss"] is not None for row in summary):
        subprocess.run(["kuva", "bar", str(endpoints), "--label-col", "batch", "--value-col", "excess_eval_loss",
                        "--x-label", "Sequences per update", "--y-label", "Validation loss difference (nats/token)",
                        "--title", "How much does the second-moment half-life matter?",
                        "--subtitle", f"Fixed β₂ minus 3.16M-token half-life  |  Positive favors 3.16M  |  Seed {seed}",
                        "--width", "790", "--height", "370", "--palette", "wong",
                        "-o", str(output / "second-moment-endpoints.svg")], check=True)
    if single_sequence:
        path = output / "batch-one-training-loss.tsv"
        write_table(path, single_sequence)
        subprocess.run(["kuva", "line", str(path), "--x", "end_million_tokens", "--y", "training_loss",
                        "--color-by", "setting", "--legend", "--palette", "wong",
                        "--x-label", "Training tokens (millions)", "--y-label", "Training loss (nats/token)",
                        "--title", "Second-moment memory at one sequence per update",
                        "--subtitle", f"Matched 30M model trajectories  |  About 1M tokens per logged mean  |  Seed {seed}",
                        "--height", "390", "--width", "790", "-o", str(output / "batch-one-training-loss.svg")], check=True)
    if curves:
        path = output / "second-moment-traces.tsv"
        write_table(path, curves)
        subprocess.run(["kuva", "line", str(path), "--x", "end_million_tokens", "--y", "excess_training_loss",
                        "--color-by", "batch", "--legend", "--palette", "wong",
                        "--x-label", "Training tokens (millions)", "--y-label", "Excess training loss (nats/token)",
                        "--title", "Training loss with a fixed second-moment decay",
                        "--subtitle", f"Fixed β₂ (0.96946) minus fixed token half-life (3.16M)  |  Seed {seed}",
                        "--height", "390", "--width", "790", "-o", str(output / "second-moment-traces.svg")], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    compare(args.root, args.seed, args.output)
