"""Select an absolute hidden-update radius on development batches and check it at other steps."""
import argparse
import json
from pathlib import Path
from statistics import mean

from experiments.pretraining_rays.probe import ARMS, PROBE_STEPS, RADII


def read_pilots(directory):
    runs = {arm: json.loads((directory / f"{arm}.json").read_text()) for arm in ARMS}
    reference = runs["adamw"]
    for name, run in runs.items():
        if name != run["arm"] or run["smoke"] or [p["step"] for p in run["probes"]] != list(PROBE_STEPS):
            raise ValueError(f"Incomplete pilot for {name}")
        for key in ("seed", "lr", "batch", "context", "steps", "parameters", "token_file_bytes",
                    "train_end_block", "dev_end_block", "hidden_names", "training_tokens_sha256", "development_tokens_sha256"):
            if run[key] != reference[key]:
                raise ValueError(f"Pilot {name} differs on {key}")
        # All three arms begin at the same parameters on the same four fresh batches.
        initial = run["probes"][0]["unchanged_losses"]
        if len(initial) != 4 or any(abs(x - y) > 1e-5 for x, y in zip(
                initial, reference["probes"][0]["unchanged_losses"], strict=True)):
            raise ValueError(f"Unmatched first-probe losses for {name}")
    return runs


def paired_losses(probe, radii=RADII):
    ordinary = next(row["losses"] for row in probe["curve"] if row["kind"] == "ordinary")
    result = {row["target_radius"]: mean(loss - base for loss, base in zip(row["losses"], ordinary, strict=True))
              for row in probe["curve"] if row["kind"] == "fixed-radius"}
    if len(ordinary) != 4 or set(result) != set(radii):
        raise ValueError(f"Incomplete development curve at step {probe['step']}")
    return result


def select(run, radii=RADII):
    pairs = [paired_losses(probe, radii) for probe in run["probes"]]
    selection, check = pairs[::2], pairs[1::2]
    winner = min(radii, key=lambda r: (mean(p[r] for p in selection), r))
    differences = [p[winner] for p in check]
    improves = mean(differences) < 0 and sum(d < 0 for d in differences) >= 3
    return dict(radius=winner, mean_selection_loss_delta=mean(p[winner] for p in selection),
                check_steps=list(PROBE_STEPS[1::2]), check_loss_deltas=differences,
                mean_check_loss_delta=mean(differences), improved_at_check_steps=sum(d < 0 for d in differences),
                decision=("extend-grid" if winner in (min(radii), max(radii)) else "confirm") if improves else "stop",
                training_seconds=sum(row["training_seconds"] for row in run["history"]),
                diagnostic_seconds=sum(p["diagnostic_seconds"] for p in run["probes"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps({name: select(run) for name, run in read_pilots(args.directory).items()}, indent=2, allow_nan=False))
