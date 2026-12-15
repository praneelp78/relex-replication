"""Recompute the factorial contrasts, all pairs and base cohorts from question-level rewards."""

import csv
from pathlib import Path

from experiments.iam_extension.repair_readout import by_base_outcome, factorial, pairs

ROOT = Path(__file__).parent


def rows(name):
    with (ROOT / f"{name}.tsv").open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def main():
    answers = {}
    for q in rows("rewards"):
        key = q.pop("question_id")
        for arm, raw in q.items():
            score = float(raw)
            by_id = answers.setdefault(arm, {})
            assert score in (-3, -1, -0.5, 3) and key not in by_id
            by_id[key] = dict(reward=score, correct=score == 3)

    assert len(answers) == 6
    for dev, roles in zip(rows("development"), rows("roles"), strict=True):
        arm = dev["arm"]
        values = list(answers[arm].values())
        assert arm == roles["arm"] and len(values) == 320
        assert sum(r["correct"] for r in values) == int(dev["correct"])
        assert sum(r["reward"] in (-0.5, 3) for r in values) == int(roles["scorable"])
        assert sum(r["reward"] == -3 for r in values) == int(dev["format_failures"])

    for name, compute in (("factorial", factorial), ("pairs", pairs), ("by-base-outcome", by_base_outcome)):
        for actual, expected in zip(compute(answers), rows(name), strict=True):
            assert {key: str(value) if value is not None else "" for key, value in actual.items()} == expected, name
        print(f"Verified {name}")


if __name__ == "__main__":
    main()
