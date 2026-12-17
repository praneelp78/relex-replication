import pytest

from experiments.query_ablation.contrast import component_norm, contrasts, sensitivity


def panel():
    return {
        (arm, step, condition): dict(a=1, b=1, c=0, d=0)
        for arm in ("iam", "adamw") for step in (100, 500) for condition in (0, 25, 50, "ordinary")
    }


def test_paired_change_keeps_puzzle_identity_and_covariance():
    data = panel()
    data["iam", 100, 50] = dict(d=0, c=0, b=1, a=0)
    data["iam", 500, 50] = dict(a=0, b=1, c=0, d=0)
    data["adamw", 500, 50]["c"] = 1
    rows = {(r["cut"], r["step"]): r for r in contrasts(data)}
    assert len(rows) == 6
    row = rows[50, "500 minus 100"]
    assert row["matched"] == 4
    assert row["iam_effect_pp"] == row["iam_lo_pp"] == row["iam_hi_pp"] == 0
    assert row["adamw_effect_pp"] == 25
    assert row["iam_minus_adamw_effect_pp"] == -25
    assert row["simultaneous_hi_pp"] > row["iam_minus_adamw_hi_pp"]
    data["adamw", 500, 25] = dict(a=1, b=1, c=0, e=0)
    with pytest.raises(ValueError, match="Unmatched"):
        list(contrasts(data))


def test_common_controls_are_selected_before_removal():
    data = panel()
    data["adamw", 500, "ordinary"]["a"] = 0
    data["iam", 500, 50] = dict(a=0, b=1, c=1, d=0)
    norms = {(arm, cut): 1.0 for arm in ("iam", "adamw") for cut in (25, 50)}
    row = next(r for r in sensitivity(data, norms)
               if r["step"] == 500 and r["arm"] == "iam" and r["compared_with_zero"] == 50)
    assert (row["flipped"], row["gained"], row["lost"]) == (2, 1, 1)
    assert (row["common_solved"], row["lost_on_common"]) == (2, 1)
    assert (row["stable_solved"], row["lost_on_stable"]) == (1, 0)


def test_query_norm_requires_both_tensor_parallel_ranks():
    first = "Query replay TP rank 0, bottom 50%, query norm 80, component norm 3\n"
    second = "Query replay TP rank 1, bottom 50%, query norm 70, component norm 4\n"
    assert component_norm(second + first, 50) == 5
    for bad in (first, first + first, first + second.replace("50%", "25%"), first + second.replace("4", "nan")):
        with pytest.raises(ValueError):
            component_norm(bad, 50)
