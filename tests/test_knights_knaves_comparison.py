import csv

import pytest

from experiments.evaluate_grid import variants
from experiments.knights_knaves_budgets import costs, plan
from experiments.knights_knaves_comparison import scale_gains
from experiments.knights_knaves_horizons import contrast
from experiments.knights_knaves_outcomes import ordinary_checkpoints, write_table
from experiments.knights_knaves_progress import transitions
from relex_replication.data import sha256_file
from relex_replication.evaluate import write_jsonl


def test_budget_brackets_use_only_evaluated_checkpoints():
    def trajectory(arm, seconds):
        return costs(arm, [
            dict(update=i, completions=256, generated_tokens=240, prompt_tokens=80,
                 retained_seconds=seconds, metric_refresh=arm == "iam" and i % 16 == 1,
                 discarded_completions=1024 if arm == "iam" and i == 41 else 0,
                 discarded_seconds=623 if arm == "iam" and i == 41 else 0)
            for i in range(1, 101)
        ])

    rows = plan(trajectory("adamw", 8), trajectory("iam", 10))
    match = {row["budget"]: row for row in rows if row["adamw_step"] == 100}
    time = match["retained_seconds"]
    assert time["iam_last_step_within"] == 80
    assert (time["iam_checkpoint_within"], time["iam_checkpoint_at_or_above"]) == (55, 100)
    assert match["elapsed_seconds"]["iam_last_step_within"] == 40
    assert match["accepted_completions"]["iam_checkpoint_within"] == 100


def test_checkpoint_transitions_separate_newly_scorable_answers():
    correct = dict(parsed=True, correct=True)
    wrong = dict(parsed=True, correct=False)
    missing = dict(parsed=False, correct=False)
    before = {1: missing, 2: wrong, 3: correct, 4: wrong}
    after = {4: wrong, 3: wrong, 2: correct, 1: correct}
    full, both = transitions({'base': before, 'raw-500': after})
    assert (full['puzzles'], full['repairs'], full['regressions']) == (4, 2, 1)
    assert (both['puzzles'], both['repairs'], both['regressions']) == (3, 1, 1)
    assert (full['difference_pp'], both['difference_pp']) == (25, 0)
    with pytest.raises(ValueError, match='Too few'):
        list(transitions({'base': before, 'raw-500': dict.fromkeys(after, missing)}))


def test_8b_projection_references(tmp_path):
    steps = [100, 200, 300, 400, 500]
    assert ordinary_checkpoints("8b") == ["base", "raw-55", *(f"raw-{step}" for step in steps)]
    results, evaluations = tmp_path / "results", tmp_path / "evaluations"
    for arm, factor in [("iam", 1), ("adamw", 2)]:
        correct = {"base": 0, "raw-55": 10}
        for step in steps:
            correct[f"raw-{step}"] = 10 + step // 10
            correct[f"horizon-{step}"] = 10 + factor * (step // 100)
        manifest = []
        for tag, _, _ in variants("8b", "kk"):
            count = 10 + factor if tag.startswith("scale-") else correct[tag]
            path = evaluations / arm / tag / "scores.jsonl"
            path.parent.mkdir(parents=True)
            ids = range(498) if arm == "iam" else reversed(range(498))
            missing = {("iam", "raw-55"): 15, ("adamw", "horizon-500"): 100}.get((arm, tag))
            write_jsonl(path, [dict(question_id=i, correct=i < count, reward=3 if i < count else
                                    (-1 if i == missing else -0.5)) for i in ids])
            manifest.append(dict(setting=tag, scores_sha256=sha256_file(path)))
        (results / arm).mkdir(parents=True)
        write_table(results / arm / "full-grid.tsv", manifest)

    scale_gains(results, evaluations, "8b")
    with (results / "scale-gains.tsv").open() as f:
        scales = list(csv.DictReader(f, delimiter="\t"))
    assert [float(row["scale"]) for row in scales] == [0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1]
    assert [(int(row["iam_net"]), int(row["adamw_net"])) for row in scales] == [(1, 2)] * 6 + [(5, 10)]
    with (results / "horizon-gains.tsv").open() as f:
        horizons = list(csv.DictReader(f, delimiter="\t"))
    assert [int(row["horizon"]) for row in horizons] == steps
    for i, row in enumerate(horizons, 1):
        assert (int(row["iam_net"]), int(row["adamw_net"])) == (-9 * i, -8 * i)
        assert float(row["adamw_minus_iam_gain_pp"]) == pytest.approx(100 * i / 498)

    with (results / "paired-grid.tsv").open() as f:
        paired = {r["setting"]: r for r in csv.DictReader(f, delimiter="\t")}
    assert len(paired) == 18
    projection = paired["horizon-500"]
    assert (projection["repairs"], projection["regressions"]) == ("5", "0")
    assert (projection["four_scorable"], projection["adamw_correct"], projection["adamw_common"]) == ("496", "20", "19")
    assert projection["iam_prefix_common"] == projection["adamw_prefix_common"] == "10"

    (evaluations / "iam/raw-300/scores.jsonl").write_text("")
    with pytest.raises(ValueError, match="Scores differ"):
        scale_gains(results, evaluations, "8b")


def test_projection_gains_preserve_pairing_and_scorability():
    right = dict(correct=True, reward=3.)
    wrong = dict(correct=False, reward=-.5)
    invalid = dict(correct=False, reward=-1.)
    projected = {1: right, 2: wrong, 3: right, 4: right}
    trained = {4: wrong, 3: invalid, 2: right, 1: wrong}
    row = contrast(projected, trained)
    assert (row['repairs'], row['regressions'], row['difference_pp']) == (3, 1, 50)
    assert (row['both_scorable'], row['net_both_scorable'], row['net_one_scorable']) == (3, 1, 1)
    with pytest.raises(ValueError, match='Mismatched'):
        contrast(projected, {1: wrong})
