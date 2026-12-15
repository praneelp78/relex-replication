from types import SimpleNamespace

import pytest
import torch
from torch import nn

from experiments.iam_extension.repair import ARMS, STEPS, config
from experiments.iam_extension.repair_worker import Probe
from relex_replication.envs import KnightsKnaves
from relex_replication.train import training_arguments


def test_kk_dev_never_reads_the_official_split(monkeypatch):
    env = KnightsKnaves()

    def source(data, people, split):
        assert split == "train"
        return [dict(prompt=[dict(content=str(i))], reward_model=dict(ground_truth={})) for i in range(4)]

    monkeypatch.setattr(env, "source", source)
    cfg = dict(data=dict(dev_question_ids=["3ppl/train/1"], train_rows=3, test_rows=1, people=[3], test_exclude=[]))
    assert [r["prompt"] for r in env.train_rows(cfg, None)] == ["0", "2", "3"]
    assert [r["prompt"] for r in env.test_rows(cfg)] == ["1"]


def test_matched_design(tmp_path):
    for name, settings in ARMS.items():
        cfg = config(tmp_path, ["3ppl/train/1"], name)
        kwargs = training_arguments(cfg, 2)
        assert kwargs["gradient_accumulation_steps"] == 32
        assert kwargs["generation_batch_size"] == 64
        assert kwargs["num_generations"] == 8
        assert kwargs["max_steps"] == STEPS
        assert kwargs["learning_rate"] == 1e-5
        iam = cfg["training"].get("input_aware_muon")
        if settings:
            assert (iam.get("hidden_lr_scale", 1), iam.get("momentum", 0)) == settings
        else:
            assert iam is None and cfg["training"]["adamw_cpu_state"]


def test_probe_sign_and_prompt_guard(tmp_path):
    model = nn.Module()
    model.model = nn.Module()
    model.model.layers = nn.ModuleDict(
        {str(i): nn.ModuleDict({f"{j}_proj": nn.Linear(2, 2, bias=False) for j in range(7)}) for i in (0, 17, 35)}
    )
    state = SimpleNamespace(is_world_process_zero=True, global_step=0)
    args = SimpleNamespace(world_size=2, gradient_accumulation_steps=32)
    callback = Probe(tmp_path, [1024] * 3)
    callback.on_train_begin(args, state, None, model=model)
    for i in range(1, 4):
        for p in model.parameters():
            p.grad = torch.ones_like(p)
        callback.on_pre_optimizer_step(args, state, None, model=model)
        with torch.no_grad():
            for p in model.parameters():
                p.sub_(0.003)
        state.global_step = i
        callback.on_step_end(args, state, None, model=model)
        logs = dict(
            reward=0,
            reward_std=1,
            loss=0,
            grad_norm=1,
            entropy=1,
            learning_rate=1e-5,
            frac_reward_zero_std=0,
            num_tokens=(1024 + 64 * 2) * i,
        )
        logs.update({"completions/mean_length": 2, "completions/clipped_ratio": 0})
        callback.on_log(args, state, None, logs=logs)
    assert callback.metrics["descent_cos"] == pytest.approx(1)
    assert callback.metrics["prior_cos"] == pytest.approx(1)
    with pytest.raises(ValueError, match="prompt"):
        callback.on_log(args, state, None, logs=logs)


def test_role_shuffle_respects_name_order_and_excludes_unscorable_answers():
    from experiments.iam_extension.repair_readout import role_checks

    truth = "Alice is a knight\nBob is a knave"
    questions = {
        i: dict(
            prompt=f"<|im_start|>user\nYou meet 2 inhabitants: {people}.", ground_truth={"solution_text_format": truth}
        )
        for i, people in enumerate(["Alice and Bob", "Bob and Alice", "Bob and Alice"])
    }
    answers = {
        i: dict(response=f"<answer>{truth}</answer>" if i < 2 else "", output_tokens=n)
        for i, n in enumerate([98, 128, 190])
    }
    scores = {i: KnightsKnaves().score(q, answers[i]["response"]) for i, q in questions.items()}
    result = role_checks("iam", questions, scores, answers)
    assert result["correct"] == result["scorable"] == 2
    assert result["median_length"] == 128 and result["at_most_128_tokens"] == 2
    assert result["shuffled_expected_correct"] == 1
    assert result["rejected_assignments"] == 0
    answers[2]["response"] = "<answer>ALICE is a knight. Bobby is a knave.</answer>"
    scores[2] = KnightsKnaves().score(questions[2], answers[2]["response"])
    updated = role_checks("iam", questions, scores, answers)
    assert updated["rejected_assignments"] == updated["rejected_missing_name"] == 1
    assert updated["rejected_expected_role_count_missing_name"] == 1
    assert updated["correct"] == result["correct"]
    scores[0]["correct"] = False
    with pytest.raises(ValueError, match="Role assignment"):
        role_checks("iam", questions, scores, answers)


def test_paired_treatments_and_interaction():
    from experiments.iam_extension.repair_readout import by_base_outcome, factorial, pairs

    def scores(values):
        return {i: dict(correct=bool(v), reward=3 if v else -0.5) for i, v in enumerate(values)}

    trial = {"base": scores([0, 0, 1, 1]), "adamw": scores([1, 1, 0, 1]), "iam": scores([1, 0, 1, 1])}
    missed, solved = by_base_outcome(trial)
    assert not missed["base_correct"] and solved["base_correct"]
    assert (missed["reference_correct"], missed["arm_correct"], missed["regressions"]) == (2, 1, 1)
    assert (solved["reference_correct"], solved["arm_correct"], solved["repairs"]) == (1, 2, 1)

    answers = {"iam": scores([0, 0, 0, 0]), "iam-x8": scores([0, 1, 0, 0]), "iam-m90": scores([0, 0, 1, 0])}
    assert not list(factorial(answers))
    answers["iam-x8-m90"] = scores([0, 1, 1, 1])
    effects = {r["effect"]: r["difference_pp"] for r in factorial(answers)}
    assert effects == {"scale": 37.5, "momentum": 37.5, "interaction": 25}
    results = list(pairs(answers))
    assert len(results) == 6
    assert results[0]["repairs"] == 1 and results[0]["regressions"] == 0
    answers["iam"][0]["reward"] = -3
    assert next(pairs(answers))["both_parseable"] == 3
    del answers["iam-x8"][0]
    with pytest.raises(ValueError, match="Unmatched"):
        list(pairs(answers))


@pytest.mark.parametrize("net, expected", [(0, 0), (2**0.5, 1), (2, 2**0.5)])
def test_sampled_weight_accumulation(net, expected):
    from experiments.iam_extension.repair_readout import movement

    result = movement([dict(rms=1, net_rms=1), dict(rms=1, net_rms=net)])
    assert result["rms_step_from_base"] == pytest.approx(1)
    assert result["accumulation_from_base"] == pytest.approx(expected)
    with pytest.raises(ValueError, match="exceeds path"):
        movement([dict(rms=1, net_rms=1.1)])


def test_screen_uses_eight_prompt_groups_per_update():
    from experiments.iam_extension.repair_readout import training

    history = []
    for i in range(1, STEPS + 1):
        row = dict(
            step=i,
            reward=3,
            reward_std=0,
            loss=0,
            grad_norm=0,
            learning_rate=1e-5,
            frac_reward_zero_std=1,
            entropy=1,
            rms=0,
            changed=0,
            net_rms=0,
            prior_cos=None,
            descent_cos=None,
            num_tokens=i * 192,
        )
        row.update({"completions/mean_length": 2, "completions/clipped_ratio": 0})
        history.append(row)
    state = dict(global_step=STEPS, log_history=history)
    blocks = list(training("iam", state, dict(prompt_tokens=[64] * STEPS)))
    assert [r["groups"] for r in blocks] == [128, 128, 256]
    assert blocks[-1]["correct_min"] == blocks[-1]["correct_max"] == 2048
    assert blocks[-1]["mean_prior_cos"] is None and blocks[-1]["n_prior_cos"] == 0
    assert blocks[-1]["accumulation_from_base"] is None
    # A stationary second block still ends one unit away from initialization.
    history[0]["rms"] = 1
    for row in history:
        row["net_rms"] = 1
    blocks = list(training("iam", state, dict(prompt_tokens=[64] * STEPS)))
    assert blocks[1]["mean_rms"] == 0 and blocks[1]["accumulation_from_base"] == 1
    assert blocks[1]["rms_step_from_base"] == pytest.approx(1 / STEPS**0.5)
    with pytest.raises(ValueError, match="Prompt totals"):
        list(training("iam", state, dict(prompt_tokens=[65] * STEPS)))


def test_sharded_model_identity():
    from experiments.iam_extension.compare import weight_digest

    files = {"config.json": "x", "one.safetensors": "a", "two.safetensors": "b"}
    assert weight_digest(files) == weight_digest(dict(reversed(files.items())))
    assert weight_digest(files) != weight_digest({**files, "two.safetensors": "c"})
    assert weight_digest({"model.safetensors": "d"}) == "d"
    with pytest.raises(ValueError):
        weight_digest({"tokenizer.json": "t"})


def test_evaluation_retry_reuses_only_finished_arm(tmp_path, monkeypatch):
    from experiments.iam_extension import repair

    dest = tmp_path / "adamw"
    model = dest / "resume" / "checkpoint-32"
    dev = tmp_path / "dev" / "adamw"
    plan = dict(prompt_tokens=[64] * STEPS)
    calls = []

    def fake_run(argv, **kwargs):
        calls.append(argv[0])
        if argv[0] == "accelerate":
            assert "env" not in kwargs
            model.mkdir(parents=True)
            (model / "model.safetensors").write_bytes(b"weights")
            rows = [
                dict(
                    step=i,
                    num_tokens=128 * i,
                    learning_rate=1e-5,
                    loss=0,
                    grad_norm=1,
                    reward=0,
                    reward_std=0,
                    **{"completions/mean_length": 1},
                )
                for i in range(1, STEPS + 1)
            ]
            state = dict(global_step=STEPS, log_history=rows)
            repair.write_json(dest / "metrics.json", state)
            repair.write_json(model / "trainer_state.json", state)
        else:
            assert kwargs["env"]["VLLM_USE_FLASHINFER_SAMPLER"] == "0"
            dev.mkdir(parents=True)
            repair.write_json(dev / "summary.json", dict(questions=320))

    monkeypatch.setattr(repair.subprocess, "run", fake_run)
    args = (tmp_path, tmp_path / "seed", "adamw", {}, plan)
    first = repair.train_or_reuse(*args)
    assert first[0] == model
    assert repair.train_or_reuse(*args) == first
    assert calls == ["accelerate"]
    assert repair.evaluate(tmp_path, "adamw", model) == dict(questions=320)
    repair.write_json(dest / "run.json", {})
    with pytest.raises(ValueError, match="identity"):
        repair.train_or_reuse(*args)
    (dest / "training.json").unlink()
    with pytest.raises(FileExistsError):
        repair.train_or_reuse(*args)


def test_larger_weight_change_can_move_fixed_inputs_less():
    from experiments.iam_extension.repair_geometry import layer_products, summarize

    x = torch.tensor([[0.0, 4.0]])
    y = torch.tensor([[2.0, 0.0]])
    p = torch.diag(torch.tensor([1.0, 0.125]))
    layer = layer_products(x, y, p.repeat(1, 2))
    raw = summarize([layer["weights"]])
    fixed = summarize([layer["responses_1"], layer["responses_2"]])
    assert raw["arm_over_adamw"] == 2
    assert fixed["arm_over_adamw"] == 0.25
    assert fixed["arm_rms"] == pytest.approx(0.5 / 2**0.5) and fixed["cosine"] == 0
    assert summarize([layer_products(x, -x, p)["weights"]])["cosine"] == -1
    with pytest.raises(ValueError, match="odd"):
        layer_products(x, y, p[:, :1])
