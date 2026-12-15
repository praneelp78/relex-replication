"""Regrade saved KK policies and compare their answers on the same 498 puzzles."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

from experiments.knights_knaves_grid import paired_counts
from experiments.knights_knaves_outcomes import write_table
from experiments.paired_results import records
from relex_replication._vendor.logic_rl import kk
from relex_replication.data import CONFIGS, load_config, sha256_file
from relex_replication.envs import KK_PREFIX, KnightsKnaves, quietly


def weight_digest(files):
    shards = {k: v for k, v in files.items() if k.endswith(".safetensors")}
    if not shards:
        raise ValueError("No evaluated weights")
    if len(shards) == 1:
        return next(iter(shards.values()))
    # For sharded models bind the filenames as well as the individual digests.
    return hashlib.sha256(json.dumps(shards, sort_keys=True).encode()).hexdigest()


def audit(folder, config, questions, *, expected=498):
    manifest = json.loads((folder / "evaluation.json").read_text())
    summary = json.loads((folder / "summary.json").read_text())
    scores = records(folder / "scores.jsonl")
    generations = records(folder / "generations.jsonl")
    if (
        manifest["env"] != "kk"
        or manifest["config"] != config
        or summary["env"] != "kk"
        or scores.keys() != questions.keys()
        or generations.keys() != questions.keys()
        or len(questions) != expected
    ):
        raise ValueError(f"Different questions or evaluation settings at {folder}")
    env = KnightsKnaves()
    for qid, q in questions.items():
        text = generations[qid]["response"]
        graded = env.score(q, text)
        if any(scores[qid][k] != v for k, v in graded.items()):
            raise ValueError(f"Grade mismatch at {folder}/{qid}")
        _, processed = quietly(kk.extract_solution, KK_PREFIX + text)
        strict = quietly(kk.validate_response_structure, processed)
        if strict and not graded["format_valid"]:
            raise ValueError(f"Strict format accepted a rejected response at {folder}/{qid}")
        scores[qid]["strict"] = strict
    correct = sum(s["correct"] for s in scores.values())
    failures = sum(not s["format_valid"] for s in scores.values())
    cap_hits = sum(
        g["finish_reason"] == "length" and g["output_tokens"] >= g["output_cap"] for g in generations.values()
    )
    lengths = mean(g["output_tokens"] for g in generations.values())
    if (
        summary["questions"] != len(scores)
        or summary["correct"] != correct
        or summary["format_failures"] != failures
        or summary["accuracy"] != correct / len(scores)
        or summary["cap_hit_rate"] != cap_hits / len(scores)
        or summary["mean_output_tokens"] != lengths
    ):
        raise ValueError(f"Inconsistent evaluation summary at {folder}")
    row = dict(
        arm=folder.parent.name,
        checkpoint=folder.name,
        correct=correct,
        questions=len(scores),
        accuracy_pct=100 * correct / len(scores),
        format_failures=failures,
        strict_valid=sum(s["strict"] for s in scores.values()),
        strict_correct=sum(s["strict"] and s["correct"] for s in scores.values()),
        length_capped=cap_hits,
        mean_response_length=lengths,
        mean_reward=mean(s["reward"] for s in scores.values()),
        model_sha256=weight_digest(manifest["model"]["files"]),
        scores_sha256=sha256_file(folder / "scores.jsonl"),
        generations_sha256=sha256_file(folder / "generations.jsonl"),
    )
    return row, scores


def compare(size, reference, checkpoints):
    config = load_config(CONFIGS / f"qwen3_{size}.json", "kk")
    puzzles = {row["question_id"]: row for row in KnightsKnaves().test_rows(config)}
    base, before = audit(reference, config, puzzles)
    rows = []
    for row, scores in [(base, before), *(audit(path, config, puzzles) for path in checkpoints)]:
        # The confidence interval is over matched puzzles and excludes seed-to-seed variation.
        delta = paired_counts(scores, before)
        if delta["repairs"] - delta["regressions"] != row["correct"] - base["correct"]:
            raise ValueError("Paired outcomes do not reproduce the marginal difference")
        # On this descriptive subset a change in parseability alone cannot produce a gain.
        common = {k for k in scores if scores[k]["reward"] in (-0.5, 3.0) and before[k]["reward"] in (-0.5, 3.0)}
        if len(common) < 2:
            raise ValueError("Too few shared parseable assignments to compare")
        cohort = paired_counts({k: scores[k] for k in common}, before)
        rows.append({**row, **delta, "both_parseable": len(common), **{f"common_{k}": v for k, v in cohort.items()}})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", choices=["4b", "8b"])
    parser.add_argument("reference", type=Path, help="Evaluation at the start of the comparison")
    parser.add_argument("checkpoints", type=Path, nargs="+", help="Directories with scores, generations and summary")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_table(args.output, compare(args.size, args.reference, args.checkpoints))


if __name__ == "__main__":
    main()
