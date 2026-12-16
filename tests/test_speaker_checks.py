"""Exercise the symbolic and parser diagnostics independently of the GPU runs."""

import pytest

from experiments.iam_extension.speaker_checks import evaluate, final_lines_match, inspect_response, violations
from relex_replication.envs import KnightsKnaves


@pytest.mark.parametrize(
    ("op", "expected"),
    [("and", "0001"), ("or", "0111"), ("->", "1101"), ("<=>", "1001")],
)
def test_statement_truth_tables(op, expected):
    expr = (op, ("telling-truth", 0), ("telling-truth", 1))
    cases = [(False, False), (False, True), (True, False), (True, True)]
    assert "".join(str(int(evaluate(expr, roles))) for roles in cases) == expected


def test_count_disagreements_between_role_and_own_claim():
    statements = (("lying", 1), ("not", ("telling-truth", 1)))
    assert violations(statements, (True, False)) == (1,)
    with pytest.raises(ValueError):
        evaluate(("unknown", 0), (True,))


def test_header_removal_is_only_a_diagnostic():
    truth = "(1) Ada is a knight\n(2) Jo is a knave"
    puzzle = {"ground_truth": {"solution_text_format": truth}}
    text = "Assistant: Here is my answer.<answer>(1) Jo is a knave\n(2) Ada is a knight</answer>"
    spec = (["Ada", "Jo"], (True, False), (("lying", 1), ("lying", 0)))
    original = KnightsKnaves().score(puzzle, text)
    row = inspect_response(spec, puzzle, original, text)
    assert original["reward"] == -3 and not row["correct"] and row["violations"] is None
    assert row["without_header_correct"] and row["literal_correct"]
    assert not final_lines_match(text + text, truth)
    assert not final_lines_match(text + " trailing text", truth)
    assert not final_lines_match(text.replace("knave", "knight"), truth)
    changed_answer = text.replace("Assistant:", "").replace("Jo is", "Assistant: Jo is")
    unchanged = inspect_response(spec, puzzle, KnightsKnaves().score(puzzle, changed_answer), changed_answer)
    assert not unchanged["header"] and not unchanged["without_header_correct"]
