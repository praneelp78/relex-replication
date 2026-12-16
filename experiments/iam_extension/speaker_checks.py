"""Check final role assignments against every speaker's statement in saved greedy KK traces."""

import argparse
import ast
import re
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import median

from experiments.iam_extension.compare import audit
from experiments.knights_knaves_outcomes import positions, write_table
from experiments.paired_results import records
from relex_replication._vendor.logic_rl import kk
from relex_replication.data import CONFIGS, load_config
from relex_replication.envs import KK_PREFIX, KnightsKnaves, quietly


def evaluate(expr, roles):
    """A knight's assertion must be true. A knave's assertion must be false."""
    match expr:
        case ("telling-truth", i):
            return roles[i]
        case ("lying", i):
            return not roles[i]
        case ("not", x):
            return not evaluate(x, roles)
        case (op, x, y):
            a, b = evaluate(x, roles), evaluate(y, roles)
            match op:
                case "and":
                    return a and b
                case "or":
                    return a or b
                case "->":
                    return not a or b
                case "<=>":
                    return a == b
    raise ValueError(f"Unrecognized statement: {expr}")


def violations(statements, roles):
    pairs = zip(statements, roles, strict=True)
    return tuple(i for i, (expr, role) in enumerate(pairs) if evaluate(expr, roles) != role)


def puzzle_spec(puzzle):
    names, gold = positions(puzzle)
    statements = ast.literal_eval(puzzle["ground_truth"]["statements"])
    expected = tuple(bit == "1" for bit in gold)
    solutions = [v for v in product([False, True], repeat=len(names)) if not violations(statements, v)]
    if solutions != [expected]:
        raise ValueError(f"Unique solution check failed on {puzzle['question_id']}")
    return names, expected, statements


def final_lines_match(text, truth):
    """Compare a single terminal answer with the gold lines, ignoring numbering and line order."""
    if text.count("<answer>") != 1 or text.count("</answer>") != 1 or not text.rstrip().endswith("</answer>"):
        return False

    def lines(s):
        return sorted(re.sub(r"^\(\d+\)\s+", "", line.strip()) for line in s.strip().splitlines())

    return lines(text.partition("<answer>")[2].partition("</answer>")[0]) == lines(truth)


def inspect_response(spec, puzzle, score, text):
    names, gold, statements = spec
    answer, _ = quietly(kk.extract_solution, KK_PREFIX + text)
    parsed = quietly(kk.parse_model_answer, answer, names) if score["format_valid"] and answer else None
    roles = tuple(parsed[n] == "knight" for n in names) if parsed else ()
    failed = violations(statements, roles) if roles else None
    if bool(roles) != (score["reward"] in (-0.5, 3)) or (failed == ()) != score["correct"]:
        raise ValueError("Symbolic and benchmark scores disagree")
    prefix, tag, reply = text.partition("<answer>")
    has_header = "Assistant:" in prefix
    alternative = score
    if has_header:
        alternative = KnightsKnaves().score(puzzle, prefix.replace("Assistant:", "", 1) + tag + reply)
    return dict(
        people=len(names),
        header=has_header,
        without_header_correct=alternative["correct"],
        without_header_scorable=alternative["reward"] in (-0.5, 3),
        literal_correct=final_lines_match(text, puzzle["ground_truth"]["solution_text_format"]),
        gold_knights=sum(gold),
        predicts_all_knights=bool(roles) and all(roles),
        roles="".join(str(int(x)) for x in roles),
        wrong_roles=sum(a != b for a, b in zip(roles, gold, strict=True)) if roles else None,
        violations=len(failed) if roles else None,
        violated_speakers=",".join(str(i + 1) for i in failed) if roles else None,
        correct=score["correct"],
    )


def analyze(size, folders, output):
    cfg = load_config(CONFIGS / f"qwen3_{size}.json", "kk")
    questions = {p["question_id"]: p for p in KnightsKnaves().test_rows(cfg)}
    specs = {qid: puzzle_spec(puzzle) for qid, puzzle in questions.items()}
    detail, summary = [], []
    for label, folder in folders.items():
        metadata, scores = audit(folder, cfg, questions)
        gens = records(folder / "generations.jsonl")
        prefixes = Counter()
        rows = []
        for qid, score in scores.items():
            text = gens[qid]["response"]
            prefix = text.partition("<answer>")[0].strip()
            prefixes[prefix] += 1
            rows.append(
                dict(
                    policy=label,
                    question_id=qid,
                    tokens=gens[qid]["output_tokens"],
                    placeholder=prefix.startswith("reasoning process here"),
                    **inspect_response(specs[qid], questions[qid], score, text),
                )
            )
        detail.extend(rows)
        valid = [r for r in rows if r["roles"]]
        summary.append(
            dict(
                policy=label,
                questions=len(rows),
                correct=metadata["correct"],
                scorable=len(valid),
                strict_valid=metadata["strict_valid"],
                capped=metadata["length_capped"],
                median_tokens=median(r["tokens"] for r in rows),
                placeholder=sum(r["placeholder"] for r in rows),
                distinct_prefixes=len(prefixes),
                largest_prefix_group=max(prefixes.values()),
                header=sum(r["header"] for r in rows),
                without_header_correct=sum(r["without_header_correct"] for r in rows),
                without_header_scorable=sum(r["without_header_scorable"] for r in rows),
                literal_correct=sum(r["literal_correct"] for r in rows),
                predicts_all_knights=sum(r["predicts_all_knights"] for r in rows),
                all_knights_correct=sum(r["predicts_all_knights"] and r["correct"] for r in rows),
                mixed_correct=sum(r["correct"] and 0 < r["gold_knights"] < r["people"] for r in rows),
                one_violation=sum(r["violations"] == 1 for r in valid),
                multiple_violations=sum(r["violations"] > 1 for r in valid),
                one_violation_multiple_wrong_roles=sum(r["violations"] == 1 and r["wrong_roles"] > 1 for r in valid),
                wrong_roles=sum(r["wrong_roles"] for r in valid),
                violations=sum(r["violations"] for r in valid),
                speakers=sum(r["people"] for r in valid),
                generations_sha256=metadata["generations_sha256"],
            )
        )
    output.mkdir(parents=True, exist_ok=True)
    write_table(output / f"{size}-summary.tsv", summary)
    write_table(output / f"{size}-roles.tsv", detail)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", choices=["4b", "8b"])
    parser.add_argument("output", type=Path)
    parser.add_argument("runs", nargs="+", metavar="LABEL=PATH")
    args = parser.parse_args()
    sources = {}
    for run in args.runs:
        label, sep, path = run.partition("=")
        if not sep or not label or not path or label in sources:
            parser.error(f"Expected a distinct LABEL=PATH, got {run!r}")
        sources[label] = Path(path)
    analyze(args.size, sources, args.output)
