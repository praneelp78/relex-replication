"""Score historical and clean 4B generations with the same role parser and speaker truth tables."""

import argparse
import csv
import re
from collections import Counter
from pathlib import Path
from statistics import median

from experiments.iam_extension.clean_kk import ARMS, EVAL_STEPS, read, recipe
from experiments.iam_extension.speaker_checks import puzzle_spec, violations
from experiments.knights_knaves_grid import paired_counts
from experiments.knights_knaves_outcomes import write_table
from experiments.paired_results import records
from relex_replication.data import read_jsonl
from relex_replication.envs import ExactKnightsKnaves

# Most frequent complete response in the untrained exact-v1 evaluation.
BASE_REPEAT = "You are a helpful assistant, who always provide explanation. You should use markdown for formatting."
ABBREVIATION = re.compile(r"(?:(?:\(\d+\)|\d+[.)]|[-*])\s*)?([A-Za-z]+)\s*:\s*([KN])[.,;]?")


def abbreviated_assignment(text):
    """Diagnostic for rejected final lists. The exact-v1 grader never calls this."""
    roles = {}
    for raw in reversed(text.splitlines()):
        if not raw.strip():
            continue
        match = ABBREVIATION.fullmatch(raw.strip().replace("**", ""))
        if not match:
            break
        name, code = match.groups()
        if name.lower() in roles:
            return {}
        roles[name.lower()] = "knight" if code == "K" else "knave"
    return roles


def prefix(text):
    if "<answer>" in text:
        return text.partition("<answer>")[0].removesuffix("</think>").strip()
    lines = text.splitlines()
    while lines and (not lines[-1].strip() or ExactKnightsKnaves.parse_line(lines[-1])):
        lines.pop()
    return "\n".join(lines).strip()


def response_state(text, score):
    if score["format_valid"]:
        return "correct" if score["correct"] else "wrong"
    return "base_repeat" if text == BASE_REPEAT else "other_invalid"


def transitions(before, after):
    if before.keys() != after.keys():
        raise ValueError("Mismatched puzzle IDs")
    counts = Counter((before[qid], after[qid]) for qid in before)
    return [dict(previous=a, current=b, puzzles=n) for (a, b), n in sorted(counts.items())]


def paired_change(before, after):
    """Split changes in solves by whether both responses gave a complete assignment."""
    if before.keys() != after.keys():
        raise ValueError("Mismatched puzzle IDs")
    valid = {"correct", "wrong"}
    common = [q for q in before if before[q] in valid and after[q] in valid]
    gained = sum(before[q] == "wrong" and after[q] == "correct" for q in common)
    lost = sum(before[q] == "correct" and after[q] == "wrong" for q in common)
    delta = paired_counts(
        {q: dict(correct=s == "correct") for q, s in after.items()},
        {q: dict(correct=s == "correct") for q, s in before.items()},
    )
    return dict(
        retained=sum(before[q] == after[q] == "correct" for q in common),
        lost=delta["regressions"],
        new=delta["repairs"],
        both_scorable=len(common),
        wrong_to_correct=gained,
        correct_to_wrong=lost,
        invalid_to_correct=delta["repairs"] - gained,
        correct_to_invalid=delta["regressions"] - lost,
        difference_pp=delta["difference_pp"],
        paired_95_lo=delta["paired_95_lo"],
        paired_95_hi=delta["paired_95_hi"],
    )


def cohorts(base, iam, adamw):
    """Split by the fixed base response. The common scorable subset varies with both policies."""
    if not base.keys() == iam.keys() == adamw.keys():
        raise ValueError("Mismatched puzzle IDs")
    repeat = {q for q in base if base[q] == "base_repeat"}
    valid = {"correct", "wrong"}
    common = {q for q in base if iam[q] in valid and adamw[q] in valid}
    for label, ids in (
        ("all", base.keys()),
        ("base_repeat", repeat),
        ("base_other", base.keys() - repeat),
        ("both_scorable", common),
    ):
        row = dict(subset=label, puzzles=len(ids))
        for name, arm in (("iam", iam), ("adamw", adamw)):
            row[f"{name}_correct"] = sum(arm[q] == "correct" for q in ids)
            row[f"{name}_scorable"] = sum(arm[q] in valid for q in ids)
        adamw_scores = {q: dict(correct=adamw[q] == "correct") for q in ids}
        iam_scores = {q: dict(correct=iam[q] == "correct") for q in ids}
        if len(ids) > 1:
            diff = paired_counts(adamw_scores, iam_scores)
            row.update(
                adamw_only=diff["repairs"],
                iam_only=diff["regressions"],
                adamw_minus_iam_pp=diff["difference_pp"],
                lo=diff["paired_95_lo"],
                hi=diff["paired_95_hi"],
            )
        yield row


def training_stage(folder, receipt, prompts):
    spec = read(folder / receipt["spec"])
    start, end = spec["start"], spec["end"]
    history = read(folder / f"state-{end}.json")["log_history"]
    times = read_jsonl(folder / Path(spec["timing"]).name)
    solves = mixed = 0
    for step, h, t in zip(range(start + 1, end + 1), history[start:], times, strict=True):
        wins = h["reward"] * 256
        groups = (1 - h["frac_reward_zero_std"]) * 32
        if not (
            step == h["step"] == t["step"]
            and t["tokens"] - t["generated"] == prompts[step]
            and h["reward"] == t["reward"]
            and 0 <= wins <= 256
            and wins == int(wins)
            and 0 <= groups <= min(32, wins, 256 - wins)
            and groups == int(groups)
        ):
            raise ValueError(f"Inconsistent training count at {folder} step {step}")
        solves += int(wins)
        mixed += int(groups)
    tokens = sum(t["generated"] for t in times)
    return dict(
        arm=folder.name,
        first=start + 1,
        last=end,
        correct=solves,
        samples=256 * len(times),
        mixed=mixed,
        groups=32 * len(times),
        generated=tokens,
        seconds=receipt["seconds"],
        h100_hours=receipt["seconds"] * 4 / 3600,
        generated_per_second=tokens / receipt["seconds"],
        median_update_seconds=median(t["seconds"] for t in times),
    )


def audit(folder, puzzles, specs, clean):
    env = ExactKnightsKnaves()
    samples = records(folder / "generations.jsonl")
    scores = records(folder / "scores.jsonl")
    if samples.keys() != puzzles.keys() or scores.keys() != puzzles.keys():
        raise ValueError(f"Puzzle set mismatch in {folder}")
    states, prefixes = {}, Counter()
    counts = Counter(
        all_knights=0, all_knaves=0, wrong_all_knights=0, violated_statements=0, statements=0,
        rejected_kn_lists=0, kn_matches=0,
    )
    for qid, row in puzzles.items():
        text = samples[qid]["response"]
        score = env.score(row, text)
        if clean and scores[qid] != dict(question_id=qid, **score):
            raise ValueError(f"Disagreement with the training grader at {qid}")
        states[qid] = response_state(text, score)
        pre = prefix(text)
        counts["placeholder"] += "reasoning process here" in text.lower()
        counts["assistant_header"] += "Assistant:" in text
        counts["cap_hit"] += samples[qid]["finish_reason"] == "length"
        counts["scorable"] += score["format_valid"]
        if not score["format_valid"]:
            abbreviated = abbreviated_assignment(text)
            gold_roles = env.roles(row["ground_truth"]["solution_text_format"])
            counts["rejected_kn_lists"] += abbreviated.keys() == gold_roles.keys()
            counts["kn_matches"] += abbreviated == gold_roles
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
    totals = Counter(states.values())
    original = read(folder / "summary.json")["correct"]
    if original != sum(score["correct"] for score in scores.values()):
        raise ValueError(f"Inconsistent original solve count in {folder}")
    lengths = [samples[q]["output_tokens"] for q in states if states[q] in {"correct", "wrong"}]
    return states, dict(
        correct=totals["correct"],
        original_correct=original,
        base_repeat=totals["base_repeat"],
        other_invalid=totals["other_invalid"],
        **counts,
        no_prefix=prefixes[""],
        most_common_nonempty_prefix=max((v for k, v in prefixes.items() if k), default=0),
        median_tokens=median(r["output_tokens"] for r in samples.values()),
        median_scorable_tokens=median(lengths) if lengths else None,
    )


def report(root, output, historical=None):
    env = ExactKnightsKnaves()
    puzzles = {r["question_id"]: r for r in env.test_rows(recipe("iam"))}
    specs = {qid: puzzle_spec(row) for qid, row in puzzles.items()}
    results, states = [], {}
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
                key = (label, arm, step)
                states[key], summary = audit(folder, puzzles, specs, label == "clean")
                results.append(dict(protocol=label, arm=arm, step=step, **summary))
    pairs, changes = [], []
    for key in states:
        label, arm, step = key
        comparisons = [(label, arm, 75), (label, "adamw", step)]
        if label == "clean":
            comparisons.extend([("historical", arm, step), ("clean", "base", 0)])
            if step == 75:
                comparisons.append((label, arm, 25))
        for ref in comparisons:
            if ref == key or ref not in states or (ref[2] == 75 and step < 75):
                continue
            changes.extend(
                dict(reference="-".join(map(str, ref)), policy="-".join(map(str, key)), **row)
                for row in transitions(states[ref], states[key])
            )
            pairs.append(
                dict(
                    reference="-".join(map(str, ref)),
                    current="-".join(map(str, key)),
                    **paired_change(states[ref], states[key]),
                )
            )
    output.mkdir(parents=True, exist_ok=True)
    if results:
        write_table(output / "scores.tsv", results)
    if pairs:
        write_table(output / "paired.tsv", pairs)
    if changes:
        write_table(output / "transitions.tsv", changes)
    matched = []
    for step in EVAL_STEPS:
        keys = [("clean", "base", 0), ("clean", "iam", step), ("clean", "adamw", step)]
        if all(key in states for key in keys):
            matched.extend(dict(step=step, **row) for row in cohorts(*(states[key] for key in keys)))
    if matched:
        write_table(output / "cohorts.tsv", matched)
    if (root / "prompts.tsv").exists():
        with (root / "prompts.tsv").open() as f:
            prompts = {int(r["step"]): int(r["prompt_tokens"]) for r in csv.DictReader(f, delimiter="\t")}
        stages = [
            training_stage(p.parent, read(p), prompts) for arm in ARMS for p in (root / arm).glob("trained-*.json")
        ]
        if stages:
            write_table(output / "training.tsv", sorted(stages, key=lambda r: (r["first"], r["arm"])))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--historical", type=Path)
    args = parser.parse_args()
    for row in report(args.root, args.output, args.historical):
        print(row)
