"""Pair query-removal effects across checkpoints and optimizers on the same puzzles."""

import argparse
import math
import re
from pathlib import Path
from statistics import NormalDist, stdev

from experiments.iam_extension.compare import audit
from experiments.knights_knaves_outcomes import write_table
from experiments.query_ablation.effects import interval
from relex_replication.data import CONFIGS, load_config
from relex_replication.envs import KnightsKnaves

ARMS = ("iam", "adamw")
STEPS = (100, 500)
CUTS = (50, 25)


def component_norm(log, cut):
    """Rows of the first query matrix are partitioned between the two TP ranks."""
    matches = re.findall(r"Query replay TP rank (\d+), bottom (\d+)%, query norm \S+, component norm (\S+)", log)
    if sorted((int(rank), int(fraction)) for rank, fraction, _ in matches) != [(0, cut), (1, cut)]:
        raise ValueError("Expected one matching query intervention on each TP rank")
    sizes = [float(norm) for _, _, norm in matches]
    if not all(math.isfinite(size) and size > 0 for size in sizes):
        raise ValueError("Invalid query component norm")
    return math.hypot(*sizes)


def read_policies(folders):
    config = load_config(CONFIGS / "qwen3_8b.json", "kk")
    puzzles = {p["question_id"]: p for p in KnightsKnaves().test_rows(config)}
    outcomes, norms = {}, {}
    for arm, (ordinary, replay) in folders.items():
        for step in STEPS:
            reference, raw = audit(ordinary / f"raw-{step}", config, puzzles)
            answers = {"ordinary": raw}
            for cut in (0, *CUTS):
                path = replay / f"step-{step}-remove-{cut}"
                meta, answers[cut] = audit(path, config, puzzles)
                if meta["model_sha256"] != reference["model_sha256"]:
                    raise ValueError(f"Different source weights at {path}")
                norm = component_norm(path.with_suffix(".log").read_text(), cut)
                if cut:
                    if norm != norms.setdefault((arm, cut), norm):
                        raise ValueError(f"Different removal magnitudes across steps for {arm}")
            for condition, scores in answers.items():
                outcomes[arm, step, condition] = {qid: int(scores[qid]["correct"]) for qid in puzzles}
    return outcomes, norms


def difference(a, b):
    if a.keys() != b.keys():
        raise ValueError("Unmatched puzzles")
    return {qid: a[qid] - b[qid] for qid in a}


def contrasts(outcomes):
    # Two cuts, each at two checkpoints and their change. Adjust across the six arm contrasts.
    critical = NormalDist().inv_cdf(1 - 0.05 / (2 * len(CUTS) * (len(STEPS) + 1)))
    for cut in CUTS:
        effects = {}
        for arm in ARMS:
            for step in STEPS:
                effects[arm, step] = difference(outcomes[arm, step, cut], outcomes[arm, step, 0])
            effects[arm, "500 minus 100"] = difference(effects[arm, 500], effects[arm, 100])
        for step in (*STEPS, "500 minus 100"):
            iam, adamw = (effects[arm, step] for arm in ARMS)
            delta = difference(iam, adamw)
            row = dict(cut=cut, step=step, matched=len(delta))
            for label, values in (("iam", iam), ("adamw", adamw), ("iam_minus_adamw", delta)):
                row.update({f"{label}_{k}": v for k, v in interval(list(values.values())).items()})
            margin = 100 * critical * stdev(delta.values()) / math.sqrt(len(delta))
            gap = row["iam_minus_adamw_effect_pp"]
            yield dict(row, simultaneous_lo_pp=gap - margin, simultaneous_hi_pp=gap + margin)


def sensitivity(outcomes, norms):
    for step in STEPS:
        def solved(arm, condition):
            return {q for q, correct in outcomes[arm, step, condition].items() if correct}

        common = solved("iam", 0) & solved("adamw", 0)
        stable = common & solved("iam", "ordinary") & solved("adamw", "ordinary")
        for arm in ARMS:
            control = solved(arm, 0)
            for condition in ("ordinary", *CUTS):
                changed = solved(arm, condition)
                yield dict(
                    step=step, arm=arm, compared_with_zero=condition,
                    removed_frobenius=norms.get((arm, condition), 0),
                    gained=len(changed - control), lost=len(control - changed),
                    flipped=len(control ^ changed), common_solved=len(common),
                    lost_on_common=len(common - changed), stable_solved=len(stable),
                    lost_on_stable=len(stable - changed),
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arm in ARMS:
        parser.add_argument(f"--{arm}", nargs=2, type=Path, required=True, metavar=("ORDINARY", "REPLAY"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.iam[1].resolve() == args.adamw[1].resolve():
        parser.error("Supply different replay folders")
    outcomes, norms = read_policies({"iam": args.iam, "adamw": args.adamw})
    rows = list(contrasts(outcomes))
    args.output.mkdir(parents=True, exist_ok=True)
    write_table(args.output / "query-contrasts.tsv", rows)
    write_table(args.output / "query-sensitivity.tsv", list(sensitivity(outcomes, norms)))
    write_table(args.output / "query-solves.tsv", [
        {"question_id": q, **{f"{arm}_{step}_{c}": d[q] for (arm, step, c), d in outcomes.items()}}
        for q in sorted(outcomes["iam", 100, 0])
    ])
