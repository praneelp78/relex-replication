"""Count repeated, new, regained and lost solutions on a fixed raw-checkpoint grid."""

import argparse
from pathlib import Path

from experiments.iam_extension.compare import audit
from experiments.knights_knaves_grid import paired_counts
from experiments.knights_knaves_outcomes import write_table
from relex_replication.data import CONFIGS, load_config
from relex_replication.envs import KnightsKnaves


def transitions(history, cohort):
    """A gain can be a puzzle solved at an earlier checkpoint and later missed."""
    ever = set()
    prev = None
    last_gain = None
    last_two = None
    for step, scores in history:
        solved = {key for key in cohort if scores[key]["correct"]}
        if prev is not None:
            before, previous = prev
            gained = solved - before
            common = {k for k in cohort if scores[k]["reward"] in (-0.5, 3) and previous[k]["reward"] in (-0.5, 3)}
            delta = paired_counts({key: scores[key] for key in cohort}, previous)
            assert delta["repairs"] == len(gained) and delta["regressions"] == len(before - solved)
            yield dict(
                step=step,
                total=len(cohort),
                before=len(before),
                correct=len(solved),
                retained=len(before & solved),
                first_observed=len(solved - ever),
                regained=len(gained & ever),
                last_gains=len(last_gain) if last_gain is not None else None,
                last_gains_retained=len(solved & last_gain) if last_gain is not None else None,
                correct_three_in_row=len(solved & last_two) if last_two is not None else None,
                never_observed=len(cohort - ever - solved),
                both_parseable=len(common),
                common_first_observed=len((solved - ever) & common),
                common_regained=len(gained & ever & common),
                common_losses=len((before - solved) & common),
                **delta,
            )
            last_two = before & solved
            last_gain = gained
        prev = solved, scores
        ever.update(solved)


def run(size, folders, output):
    cfg = load_config(CONFIGS / f"qwen3_{size}.json", "kk")
    questions = {row["question_id"]: row for row in KnightsKnaves().test_rows(cfg)}
    steps = [int(p.name.removeprefix("raw-")) for p in folders]
    if len(steps) < 2 or any(p.name != f"raw-{steps[0] + 100 * i}" for i, p in enumerate(folders)):
        raise ValueError("Pass a single trajectory of raw checkpoints spaced 100 steps apart")
    history, metadata = [], []
    for step, folder in zip(steps, folders, strict=True):
        row, scores = audit(folder, cfg, questions)
        metadata.append(row)
        history.append((step, scores))
    rows = []
    for group in ["all", *sorted({key.split("/")[0] for key in questions})]:
        keys = {k for k in questions if group == "all" or k.split("/")[0] == group}
        rows.extend(dict(group=group, **r) for r in transitions(history, keys))
    output.mkdir(parents=True, exist_ok=True)
    write_table(output / "checkpoints.tsv", metadata)
    write_table(output / "transitions.tsv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", choices=["4b", "8b"])
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.size, args.folders, args.output)
