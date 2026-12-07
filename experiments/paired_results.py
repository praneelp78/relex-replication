"""Compare completed AdamW and Input-Aware Muon evaluations on identical items."""

import argparse
import csv
import json
from pathlib import Path


def records(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    indexed = {row["question_id"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"duplicate question IDs at {path}")
    return indexed


def paired(results):
    from relex_replication.analyze import cohort

    for measured in sorted((results / "input-aware-muon").glob("*/*/scores.jsonl")):
        task, variant = measured.parent.parent.name, measured.parent.name
        if variant in {"base", "released"}:
            continue
        control = results / "adamw" / task / variant
        base = results / "input-aware-muon" / task / "base"
        if not (base / "summary.json").exists():
            base = results / "shared" / task / "base"
        if not all((d / "summary.json").exists() for d in [measured.parent, control, base]):
            continue

        a, b, base_scores = (records(p / "scores.jsonl") for p in [measured.parent, control, base])
        generations = [records(p / "generations.jsonl") for p in [measured.parent, control, base]]
        if any(x.keys() != a.keys() for x in [b, base_scores, *generations]):
            raise ValueError(f"{task}/{variant} covers different evaluation items")
        groups = {}
        for qid in a:
            if task.endswith("-fc") and "relevance" in a[qid]["category"]:
                continue
            ia, adam, orig = [bool(s[qid]["correct"]) for s in [a, b, base_scores]]
            ia_mode, adam_mode, base_mode = [cohort(g[qid]) for g in generations]
            for subset in ("all", base_mode):
                row = groups.setdefault(
                    subset,
                    dict(
                        items=0,
                        iam_correct=0,
                        adamw_correct=0,
                        iam_only=0,
                        adamw_only=0,
                        base_failures=0,
                        iam_repairs=0,
                        adamw_repairs=0,
                        iam_regressions=0,
                        adamw_regressions=0,
                        iam_repetitive=0,
                        adamw_repetitive=0,
                    ),
                )
                row["items"] += 1
                row["iam_correct"] += ia
                row["adamw_correct"] += adam
                row["iam_only"] += ia and not adam
                row["adamw_only"] += adam and not ia
                row["base_failures"] += not orig
                row["iam_repairs"] += ia and not orig
                row["adamw_repairs"] += adam and not orig
                row["iam_regressions"] += orig and not ia
                row["adamw_regressions"] += orig and not adam
                row["iam_repetitive"] += ia_mode == "heavy_repetition"
                row["adamw_repetitive"] += adam_mode == "heavy_repetition"
        for subset, row in groups.items():
            yield {
                "task": task,
                "variant": variant,
                "base_cohort": subset,
                "accuracy_difference_pp": 100 * (row["iam_only"] - row["adamw_only"]) / row["items"],
                **row,
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = list(paired(args.results))
    if not rows:
        parser.exit(1, "No completed matched optimizer pairs found.\n")
    with args.output.open("w") as file:
        writer = csv.DictWriter(file, rows[0], delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
