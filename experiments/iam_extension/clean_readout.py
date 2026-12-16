"""Score historical and clean 4B generations with the same role parser and speaker truth tables."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import median

from experiments.iam_extension.clean_kk import ARMS, EVAL_STEPS, read, recipe
from experiments.iam_extension.speaker_checks import puzzle_spec, violations
from experiments.knights_knaves_outcomes import write_table
from experiments.paired_results import records
from relex_replication.envs import ExactKnightsKnaves


def prefix(text):
    if "<answer>" in text:
        return text.partition("<answer>")[0].removesuffix("</think>").strip()
    lines = text.splitlines()
    while lines and (not lines[-1].strip() or ExactKnightsKnaves.parse_line(lines[-1])):
        lines.pop()
    return "\n".join(lines).strip()


def audit(folder, puzzles, specs, clean):
    env = ExactKnightsKnaves()
    samples = records(folder / "generations.jsonl")
    scores = records(folder / "scores.jsonl")
    if samples.keys() != puzzles.keys() or scores.keys() != puzzles.keys():
        raise ValueError(f"Puzzle set mismatch in {folder}")
    solved, prefixes = set(), Counter()
    counts = Counter(all_knights=0, all_knaves=0, wrong_all_knights=0, violated_statements=0, statements=0)
    for qid, row in puzzles.items():
        text = samples[qid]["response"]
        score = env.score(row, text)
        if clean and scores[qid] != dict(question_id=qid, **score):
            raise ValueError(f"Disagreement with the training grader at {qid}")
        pre = prefix(text)
        counts["placeholder"] += "reasoning process here" in text.lower()
        counts["assistant_header"] += "Assistant:" in text
        counts["cap_hit"] += samples[qid]["finish_reason"] == "length"
        counts["scorable"] += score["format_valid"]
        if not score["format_valid"]:
            continue
        prefixes[pre] += 1
        names, gold, statements = specs[qid]
        roles = env.assignment(text)
        bits = tuple(roles[name.lower()] == "knight" for name in names)
        failed = violations(statements, bits)
        if (not failed) != score["correct"]:
            raise ValueError(f"Logical inconsistency at {qid}")
        counts["all_knights"] += all(bits)
        counts["all_knaves"] += not any(bits)
        counts["wrong_all_knights"] += all(bits) and not all(gold)
        counts["violated_statements"] += len(failed)
        counts["statements"] += len(bits)
        if not failed:
            solved.add(qid)
    return solved, dict(
        correct=len(solved),
        **counts,
        no_prefix=prefixes[""],
        most_common_nonempty_prefix=max((v for k, v in prefixes.items() if k), default=0),
        median_tokens=median(r["output_tokens"] for r in samples.values()),
    )


def report(root, output, historical=None):
    env = ExactKnightsKnaves()
    puzzles = {r["question_id"]: r for r in env.test_rows(recipe("iam"))}
    specs = {qid: puzzle_spec(row) for qid, row in puzzles.items()}
    results, solved = [], {}
    for label, directory in [("historical", historical), ("clean", root)]:
        if directory is None:
            continue
        for arm in ("base", *ARMS):
            for step in (0,) if arm == "base" else EVAL_STEPS:
                folder = directory / arm / f"raw-{step}"
                if not (folder / "summary.json").exists():
                    continue
                if label == "clean":
                    info = read(folder / "evaluation.json")
                    if info["config"]["data"] != recipe("iam")["data"] or info["env"] != "kk":
                        raise ValueError("Incorrect evaluation protocol")
                    if step:
                        receipts = [read(p)["weights"] for p in (directory / arm).glob("trained-*.json")]
                        expected = {r[str(step)] for r in receipts if str(step) in r}
                        if expected != {info["model"]["files"]["model.safetensors"]}:
                            raise ValueError(f"No verified export for {folder}")
                wins, summary = audit(folder, puzzles, specs, label == "clean")
                solved[(label, arm, step)] = wins
                results.append(dict(protocol=label, arm=arm, step=step, **summary))
    pairs = []
    for key, wins in solved.items():
        label, arm, step = key
        comparisons = [(label, arm, 75), (label, "adamw", step)]
        if label == "clean":
            comparisons.extend([("historical", arm, step), ("clean", "base", 0)])
        for ref in comparisons:
            if ref == key or ref not in solved or (ref[2] == 75 and step < 75):
                continue
            prior = solved[ref]
            pairs.append(
                dict(
                    reference="-".join(map(str, ref)),
                    current="-".join(map(str, key)),
                    retained=len(prior & wins),
                    lost=len(prior - wins),
                    new=len(wins - prior),
                )
            )
    output.mkdir(parents=True, exist_ok=True)
    if results:
        write_table(output / "scores.tsv", results)
    if pairs:
        write_table(output / "paired.tsv", pairs)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--historical", type=Path)
    args = parser.parse_args()
    for row in report(args.root, args.output, args.historical):
        print(row)
