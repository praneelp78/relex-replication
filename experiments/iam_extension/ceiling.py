"""Track late 8B GRPO gains on the fixed 498-puzzle benchmark, including follow-up scores."""

import argparse
from pathlib import Path

from experiments.iam_extension.compare import audit
from experiments.iam_extension.retention import transitions
from experiments.knights_knaves_grid import paired_counts
from experiments.knights_knaves_outcomes import write_table
from relex_replication.data import CONFIGS, load_config
from relex_replication.envs import KnightsKnaves


def status(counts):
    """Operational stopping rule only. Extra ten-step probes cannot replace a 100-step interval."""
    last = max(counts)
    end = last // 100 * 100
    if any(s % 100 not in (0, 10) or not 0 <= n <= 498 for s, n in counts.items()):
        raise ValueError("Invalid step or held-out count")
    if any(s not in counts for s in range(100, end + 1, 100)):
        raise ValueError("Incomplete checkpoint grid")
    if counts[last] < max(counts.values()) - 5:
        return "check regression"

    # A later scheduled checkpoint can also serve as the ten-or-more-update confirmation.
    for candidate in (end - 100, end):
        if candidate < 300:
            continue
        peak = max(n for s, n in counts.items() if s <= candidate - 200)
        if all(abs(n - peak) <= 5 for s, n in counts.items() if s >= candidate - 100):
            return "plateau" if last >= candidate + 10 else "check ten more updates"
    return "continue"


def analyze(base, additions, output):
    cfg = load_config(CONFIGS / "qwen3_8b.json", "kk")
    questions = {q["question_id"]: q for q in KnightsKnaves().test_rows(cfg)}
    output.mkdir(exist_ok=True, parents=True)
    policies = {}
    for arm, extra in additions.items():
        folders = {s: base / arm / f"raw-{s}" for s in range(100, 501, 100)}
        for root in extra:
            for summary in root.glob("raw-*/summary.json"):
                folder = summary.parent
                step = int(folder.name.removeprefix("raw-"))
                if step <= 500 or step in folders:
                    raise ValueError(f"Duplicate or wrong branch at {folder}")
                folders[step] = folder
        history, rows = [], []
        for step, folder in sorted(folders.items()):
            row, results = audit(folder, cfg, questions)
            history.append((step, results))
            rows.append(dict(row, arm=arm, step=step))
        counts = {row["step"]: row["correct"] for row in rows}
        decision = status(counts)
        write_table(output / f"{arm}-checkpoints.tsv", rows)
        write_table(output / f"{arm}-changes.tsv", list(transitions(history, set(questions))))
        print(arm, counts, decision)
        policies[arm] = dict(history)

    # Fix the same late 500-step subset for both arms. No later outputs determine membership.
    steps = (300, 400, 500)
    subset = {
        key for key in questions
        if all(p[s][key]["reward"] in (-0.5, 3) for p in policies.values() for s in steps)
    }
    if len(subset) < 2:
        raise ValueError("Too few consistently scorable puzzles")
    rows = []
    for arm, history in policies.items():
        for step in steps:
            outcomes = {q: history[step][q] for q in subset}
            correct = sum(v["correct"] for v in outcomes.values())
            rows.append(dict(arm=arm, step=step, puzzles=len(subset), correct=correct,
                             **paired_counts(outcomes, history[300])))
    write_table(output / "common-300-500.tsv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="Original iam/ and adamw/ raw evaluations")
    parser.add_argument("output", type=Path)
    for name in ("iam", "adamw"):
        parser.add_argument(f"--{name}", type=Path, action="append", default=[], help="Additional raw evaluations")
    args = parser.parse_args()
    analyze(args.base, {"iam": args.iam, "adamw": args.adamw}, args.output)
