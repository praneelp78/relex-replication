"""Track which held-out MATH answers two checkpoints of the same policy retain or change."""
import argparse
from collections import Counter
import csv
from pathlib import Path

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
    for arm in ("input-aware-muon", "adamw"):
        directory = results / arm / task
        earlier = records(directory / f"raw-{before}" / "scores.jsonl")
        later = records(directory / f"raw-{after}" / "scores.jsonl")
        if not (ids == earlier.keys() == later.keys()):
            raise ValueError(f"{arm} checkpoint question IDs differ from base")
        counts = Counter((modes[i], base_scores[i]["correct"], earlier[i]["correct"], later[i]["correct"])
                         for i in ids)
        for mode in COHORTS:
            for original in (False, True):
                yield (arm, before, after, mode, int(original),
                       *(counts[mode, original, old, new] for old in (False, True) for new in (False, True)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--steps", type=int, nargs=2, required=True, metavar=("FROM", "TO"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 < args.steps[0] < args.steps[1]:
        parser.error("steps must be positive and increasing")
    rows = list(transitions(args.results, *args.steps))
    with args.output.open("w", newline="") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(("optimizer", "from_update", "to_update", "base_output", "base_correct",
                         "wrong_to_wrong", "wrong_to_right", "right_to_wrong", "right_to_right"))
        writer.writerows(rows)
