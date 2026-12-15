from experiments.iam_extension.retention import transitions


def test_new_answers_regressions_and_recovery():
    keys = set("abcdef")
    history = [
        (i * 100, {k: dict(correct=k in s, reward=3 if k in s else -0.5) for k in keys})
        for i, s in enumerate(["ab", "bcd", "abde"], 1)
    ]
    history[1][1]["e"]["reward"] = -3
    early, late = transitions(history, keys)
    assert early["last_gains"] is None and early["first_observed"] == 2
    assert late["common_first_observed"] == 0 and late["common_regained"] == 1
    assert late["correct"] == 4
    assert late["first_observed"] == 1 and late["regained"] == 1
    assert late["last_gains"] == 2 and late["last_gains_retained"] == 1
    assert late["correct_three_in_row"] == 1 and late["never_observed"] == 1
    assert late["retained"] == 2 and late["regressions"] == 1
    assert late["repairs"] == 2
