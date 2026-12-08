"""Track which held-out MATH answers two checkpoints of the same policy retain or change."""
import argparse
from collections import Counter
import csv
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

from experiments.paired_results import records
from relex_replication.analyze import COHORTS, cohort


def transitions(results, before, after):
    task = "1.5b-math"
    base = results / "shared" / task / "base"
    base_scores = records(base / "scores.jsonl")
    base_outputs = records(base / "generations.jsonl")
    ids = base_scores.keys()
    if len(ids) != 5000 or ids != base_outputs.keys():
        raise ValueError("Expected 5,000 aligned MATH base scores and outputs")
    modes = {qid: cohort(row) for qid, row in base_outputs.items()}
    rows = []
    lead_changes = dict.fromkeys(ids, 0)
    for arm, sign in (("input-aware-muon", -1), ("adamw", 1)):
        directory = results / arm / task
        earlier = records(directory / f"raw-{before}" / "scores.jsonl")
        later = records(directory / f"raw-{after}" / "scores.jsonl")
        if not (ids == earlier.keys() == later.keys()):
            raise ValueError(f"{arm} checkpoint question IDs differ from base")
        counts = Counter()
        for i in ids:
            old, new = earlier[i]["correct"], later[i]["correct"]
            counts[modes[i], base_scores[i]["correct"], old, new] += 1
            lead_changes[i] += sign * (int(new) - int(old))
        for mode in COHORTS:
            for original in (False, True):
                rows.append((arm, before, after, mode, int(original),
                             *(counts[mode, original, old, new] for old in (False, True) for new in (False, True))))
    changes = lead_changes.values()
    delta = 100 * mean(changes)
    width = 1.96 * 100 * stdev(changes) / sqrt(len(changes))
    frequencies = Counter(changes)
    gap = dict(from_update=before, to_update=after, items=len(changes), adamw_lead_change_pp=delta,
               paired_ci_low_pp=delta-width, paired_ci_high_pp=delta+width)
    gap.update({f"items_with_change_{k}": frequencies[k] for k in range(-2, 3)})
    return rows, gap


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--steps", type=int, nargs=2, required=True, metavar=("FROM", "TO"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gap-output", type=Path, help="write the paired change in AdamW's accuracy lead")
    args = parser.parse_args()
    if not 0 < args.steps[0] < args.steps[1]:
        parser.error("steps must be positive and increasing")
    rows, gap = transitions(args.results, *args.steps)
    with args.output.open("w", newline="") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(("optimizer", "from_update", "to_update", "base_output", "base_correct",
                         "wrong_to_wrong", "wrong_to_right", "right_to_wrong", "right_to_right"))
        writer.writerows(rows)
    if args.gap_output:
        with args.gap_output.open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=gap.keys(), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerow(gap)
