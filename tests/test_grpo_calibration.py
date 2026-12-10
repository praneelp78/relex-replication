import json

import pytest

from experiments.grpo_calibration import prepare, run
from relex_replication.data import load_config


@pytest.fixture
def pilot(tmp_path, monkeypatch):
    plan, evidence = tmp_path / "plan", tmp_path / "results"
    splits = {"fit": {"rows": 6986}, "dev": {"rows": prepare.DEV_SIZE}}
    monkeypatch.setattr(prepare, "split_rows", lambda base, out: splits)
    manifest = prepare.prepare(plan)
    record_cells(manifest["cells"], plan, evidence)
    return plan, evidence


def record_cells(cells, plan, evidence):
    for cell in cells:
        name = cell["name"]
        cfg = json.loads((plan / f"{name}.json").read_text())
        step = cfg["training"]["grpo"]["max_steps"]
        target = evidence / name / f"step-{step}"
        target.mkdir(parents=True)
        model = {"path": f"/scratch/{name}/trajectory/global_step_{step}"}
        evaluation = {"config": cfg, "env": "math", "model": model}
        (target / "evaluation.json").write_text(json.dumps(evaluation))
        if cell["arm"] == "input-aware-muon":
            cfg["training"]["input_aware_muon"] = {"damping": 0.001, "refresh": 16}
        receipt = {"config": cfg, "world_size": 2, "env": "math"}
        (target.parent / "run.json").write_text(json.dumps(receipt))
        # A tie between interior rates should select the smaller one.
        scores(target, 300 if cell["lr"] in (1e-6, 3e-6) else 290)


def scores(target, correct):
    total = prepare.DEV_SIZE
    rows = [json.dumps(dict(question_id=i, correct=i < correct)) for i in range(total)]
    (target / "scores.jsonl").write_text("\n".join(rows))
    (target / "summary.json").write_text(json.dumps(dict(correct=correct, questions=total)))


def test_confirmation_uses_matched_seeds_and_separate_test_split(pilot):
    plan, evidence = pilot
    run.select(plan, evidence)
    result = json.loads((plan / "confirm.json").read_text())
    assert len(result["ranking"]) == 16
    assert len(result["cells"]) == 8
    assert {(c["arm"], c["prompts"], c["seed"], c["lr"]) for c in result["cells"]} == {
        (arm, batch, seed, 1e-6) for arm in prepare.ARMS for batch in prepare.PROMPTS for seed in (2, 3)}
    for cell in result["cells"]:
        cfg = json.loads((plan / (cell["name"] + ".json")).read_text())
        assert cfg["data"]["test"] == load_config()["data"]["test"]
        training = cfg["training"]
        assert training["completions_per_update"] * training["grpo"]["max_steps"] == 25_600


@pytest.mark.parametrize("rate", ["3e-07", "1e-05"])
def test_boundary_winner_stops_before_writing_any_confirmations(pilot, rate):
    plan, evidence = pilot
    scores(evidence / f"input-aware-muon-p32-lr{rate}" / "step-25", 301)
    with pytest.raises(ValueError, match="Extend the matched pilot LR grid"):
        run.select(plan, evidence)
    assert not list(plan.glob("confirm*"))


def test_extended_search_reuses_interior_winner_after_matching_all_arms(pilot):
    plan, evidence = pilot
    scores(evidence / "input-aware-muon-p32-lr1e-05" / "step-25", 301)
    extended = prepare.prepare(plan, rates=(*prepare.RATES, 3e-5))
    record_cells([c for c in extended["cells"] if c["lr"] == 3e-5], plan, evidence)
    run.select(plan, evidence)
    result = json.loads((plan / "confirm.json").read_text())
    assert len(result["ranking"]) == 20
    selected = [c["lr"] for c in result["cells"] if c["arm"] == "input-aware-muon" and c["prompts"] == 32]
    assert selected == [1e-5, 1e-5]


@pytest.mark.parametrize("artifact", ["run.json", "step-100/evaluation.json"])
def test_swapped_optimizer_arms_rejected_even_with_same_config(pilot, artifact):
    plan, evidence = pilot
    source = evidence / "adamw-p8-lr1e-06" / artifact
    target = evidence / "input-aware-muon-p8-lr1e-06" / artifact
    target.write_bytes(source.read_bytes())
    with pytest.raises(ValueError, match="Training identity|another pilot"):
        run.select(plan, evidence)
    assert not list(plan.glob("confirm*"))
