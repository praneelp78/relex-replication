"""Verify all Figure 4 terminal evaluations and summarize validation loss across seeds."""
import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


def readout(root, csv_path):
    manifest = json.loads((root / "manifest.json").read_text())
    trials = manifest["trials"]
    ids = {trial["id"] for trial in trials}
    if len(ids) != 1820 or len(trials) != 1820:
        raise ValueError("Incomplete Figure 4 manifest")
    values = defaultdict(list)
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
        values[trial["axis"], trial["batch"], trial["value"]].append(loss)
    print(json.dumps({"expected": len(trials), "finite": complete, "diverged": diverged,
                      "pending": len(trials) - complete - diverged}))
    if csv_path:
        with csv_path.open("w", newline="") as out:
            rows = csv.writer(out)
            rows.writerow(["axis", "batch", "value", "evaluated_seeds", "diverged_seeds", "finite_mean_loss", "finite_sd"])
            for key, losses in sorted(values.items()):
                finite = [x for x in losses if x is not None]
                rows.writerow([*key, len(losses), len(losses) - len(finite), statistics.mean(finite) if finite else "",
                               statistics.stdev(finite) if len(finite) > 1 else ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    readout(args.root, args.csv)
