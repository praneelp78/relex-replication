"""Contract for the clean 4B rerun, independent of network and model weights."""

import json

import pytest

from relex_replication.envs import ExactKnightsKnaves, KnightsKnaves, chatml, get_env

GOLD = "(1) Vera is a knight\n(2) Leo is a knave"
TRUTH = {"solution_text_format": GOLD}
ROW = {"ground_truth": TRUTH}
ENV = ExactKnightsKnaves()


def test_whole_repeated_text_includes_unscorable_rows():
    from experiments.iam_extension.clean_readout import BASE_REPEAT, response_state, transitions

    texts = [BASE_REPEAT, BASE_REPEAT + "\n", BASE_REPEAT + "\n" + GOLD, GOLD.replace("knave", "knight")]
    states = {str(i): response_state(s, ENV.score(ROW, s)) for i, s in enumerate(texts)}
    assert states == {"0": "base_repeat", "1": "other_invalid", "2": "correct", "3": "wrong"}
    change = transitions(states, dict.fromkeys(states, "correct"))
    assert dict(previous="base_repeat", current="correct", puzzles=1) in change
    assert sum(r["puzzles"] for r in change) == 4
    with pytest.raises(ValueError, match="Mismatched"):
        transitions(states, {})


def test_abbreviation_audit_leaves_grades_unchanged():
    from experiments.iam_extension.clean_readout import abbreviated_assignment

    text = "Analysis\n- **Leo**: N\n(2) Vera: K"
    assert abbreviated_assignment(text) == ENV.roles(GOLD)
    assert ENV.score(ROW, text)["reward"] == 0
    assert not abbreviated_assignment(text + "\nLeo: K")
    assert not abbreviated_assignment(text + "\nTherefore that is the answer.")
    assert abbreviated_assignment("Leo: N").keys() != ENV.roles(GOLD).keys()


def test_gains_from_complete_answers_and_newly_scorable_answers_are_separate():
    from experiments.iam_extension.clean_readout import paired_change

    before = dict(a="base_repeat", b="wrong", c="other_invalid", d="correct", e="correct", f="correct")
    after = dict(a="correct", b="correct", c="correct", d="other_invalid", e="wrong", f="correct")
    change = paired_change(before, after)
    assert change["retained"] == 1
    assert change["both_scorable"] == 3
    assert change["wrong_to_correct"] == change["correct_to_wrong"] == 1
    assert change["new"] == 3 and change["invalid_to_correct"] == 2
    assert change["lost"] == 2 and change["correct_to_invalid"] == 1
    assert change["difference_pp"] == pytest.approx(100 / 6)
    with pytest.raises(ValueError, match="Mismatched"):
        paired_change(before, {})


def test_fixed_base_and_post_training_subsets_are_distinct():
    from experiments.iam_extension.clean_readout import cohorts

    base = dict(a="base_repeat", b="base_repeat", c="correct", d="wrong")
    iam = dict(a="wrong", b="base_repeat", c="correct", d="correct")
    adamw = dict(a="correct", b="correct", c="wrong", d="other_invalid")
    rows = {r["subset"]: r for r in cohorts(base, iam, adamw)}
    assert rows["all"]["adamw_minus_iam_pp"] == 0
    assert rows["base_repeat"]["adamw_only"] == 2
    assert rows["base_other"]["iam_only"] == 2
    assert rows["both_scorable"]["puzzles"] == 2
    assert rows["both_scorable"]["iam_only"] == rows["both_scorable"]["adamw_only"] == 1
    with pytest.raises(ValueError, match="Mismatched"):
        list(cohorts(base, iam, {}))


def test_training_counts_only_the_resumed_interval(tmp_path):
    from experiments.iam_extension.clean_readout import training_stage

    def save(name, data):
        (tmp_path / name).write_text(json.dumps(data))

    save("segment.json", dict(start=1, end=2, timing="/remote/timing.jsonl"))
    row = dict(step=2, reward=3 / 256, frac_reward_zero_std=30 / 32)
    save("state-2.json", dict(log_history=[{}, row]))
    save("timing.jsonl", dict(**row, tokens=900, generated=500, seconds=10))
    receipt = dict(spec="segment.json", seconds=12)
    stage = training_stage(tmp_path, receipt, {2: 400})
    assert (stage["correct"], stage["samples"], stage["mixed"], stage["groups"]) == (3, 256, 2, 32)
    assert stage["generated_per_second"] == 500 / 12
    with pytest.raises(ValueError, match="Inconsistent"):
        training_stage(tmp_path, receipt, {2: 399})


def test_protocol_is_opt_in_and_keeps_the_user_puzzle(monkeypatch):
    assert type(get_env("kk", {})) is KnightsKnaves
    with pytest.raises(ValueError):
        get_env("kk", {"data": {"kk_protocol": "typo"}})
    clean = get_env("kk", {"data": {"kk_protocol": "exact-v1"}})
    prompt = chatml("Puzzle.\n", "reasoning process here") + "<think>"
    monkeypatch.setattr(KnightsKnaves, "rows", lambda *a: [{"prompt": prompt, **ROW}])
    (row,) = clean.rows({}, "train")
    assert row == {"prompt": chatml("Puzzle.\n", clean.instruction), **ROW}
    for fragment in ("Vera", "reasoning process here", "<think>", "Zoey", "answer here"):
        assert fragment not in row["prompt"]


@pytest.mark.parametrize("prefix", ["", "Assistant: checking...\n", "reasoning process here </think>"])
def test_only_the_terminal_assignment_earns_credit(prefix):
    answer = prefix + "<answer>\n- leo is a KNAVE.\n(2) Vera is a knight\n</answer>\n"
    assert ENV.score(ROW, answer) == dict(correct=True, format_valid=True, reward=1.0)
    wrong = answer.replace("KNAVE", "knight")
    assert ENV.score(ROW, wrong) == dict(correct=False, format_valid=True, reward=0.0)
    assert ENV.reward([answer, wrong], [json.dumps(TRUTH), TRUTH]) == [1.0, 0.0]


@pytest.mark.parametrize(
    "response",
    [
        "Vera: knight\nVera: knight\nLeo: knave",
        f"<answer>{GOLD}</answer> trailing",
        f"<answer>{GOLD}</answer><answer>{GOLD}</answer>",
        f"<answer>{GOLD}\nVERA is a knight</answer>",
        f"<answer>{GOLD}\nLeo is a knight</answer>",
        f"<answer>{GOLD}\nJoe is a knight</answer>",
        f"<answer>{GOLD}",
        "<answer>Vera is a knight</answer>",
        "<answer>reasoning process here</answer>",
    ],
)
def test_rejects_ambiguous_incomplete_and_copied_answers(response):
    assert ENV.score(ROW, response) == dict(correct=False, format_valid=False, reward=0.0)


def test_plain_final_list_and_markdown():
    for response in (GOLD, "Assistant: Prose.\n**Leo**: knave\nVera: knight", "- Vera: a knight\n- Leo: knave"):
        assert ENV.score(ROW, response)["correct"]
    assert not ENV.score(ROW, "Vera: knight\nThen maybe\nLeo: knave")["format_valid"]
    assert not ENV.score(ROW, GOLD + "\nActually unclear.")["format_valid"]


def test_matched_recipes_and_fresh_output_guards(tmp_path):
    from experiments.iam_extension import clean_kk as clean
    from relex_replication.train import prepare_output, training_arguments

    base = tmp_path / "base"
    base.mkdir()
    configs = []
    for arm in clean.ARMS:
        local = tmp_path / "local"
        spec = clean.read(clean.prepare(tmp_path, local, base, arm, 0, 75))
        assert spec["start"] == 0 and spec["horizon"] == 500
        cfg = clean.recipe(arm)
        prepare_output(cfg, "kk", 4, local / arm, None)
        args = training_arguments(cfg, 4)
        assert args["gradient_accumulation_steps"] == 32
        assert args["num_generations"] == 8 and args["learning_rate"] == 1e-6
        with pytest.raises(FileExistsError):
            clean.prepare(tmp_path, local, base, arm, 0, 75)
        del cfg["training"]["input_aware_muon" if arm == "iam" else "adamw_cpu_state"]
        configs.append(cfg)
    assert configs[0] == configs[1]


def test_recovery_after_scratch_loss(tmp_path, monkeypatch):
    import shutil
    from types import SimpleNamespace

    from experiments.iam_extension import clean_kk as clean
    from relex_replication.train import prepare_output

    base, scratch, secondary = [tmp_path / name for name in ("base", "scratch", "secondary")]
    base.mkdir()
    clean.prepare(tmp_path, scratch, base, "iam", 0, 75)
    local = scratch / "iam"
    ckpt = local / "resume/checkpoint-75"
    ckpt.mkdir(parents=True)
    for name in ["model.safetensors", "optimizer.pt", "scheduler.pt", *(f"rng_state_{i}.pth" for i in range(4))]:
        (ckpt / name).write_text(name)
    clean.write_json(ckpt / "trainer_state.json", dict(global_step=75, log_history=[{}] * 75))
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=70 * 2**30))
    assert not clean.archive(tmp_path, scratch, secondary, "iam", 75)
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=160 * 2**30))
    assert clean.archive(tmp_path, scratch, secondary, "iam", 75)
    shutil.rmtree(scratch)
    clean.prepare(tmp_path, scratch, base, "iam", 75, 250)
    assert (ckpt / "optimizer.pt").read_text() == "optimizer.pt" and not (ckpt / "optimizer.pt").is_symlink()
    prepare_output(clean.recipe("iam"), "kk", 4, local, ckpt)
