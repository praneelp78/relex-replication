import json
from types import SimpleNamespace

import pytest

from experiments.iam_extension import confirmation as study
from experiments.iam_extension.clock import mfu
from experiments.iam_extension.confirmation_readout import costs
from experiments.iam_extension.run import manifest
from experiments.iam_extension.sweep import write_json
from relex_replication.train import training_arguments


def example():
    return dict(
        screen_dev=[f"3ppl/train/{i}" for i in range(320)],
        evaluation=[f"4ppl/train/{i}" for i in range(900)],
        prompt_tokens=[512] * 100,
    )


def test_confirmation_matches_full_batch_and_excludes_both_sets():
    plan = example()
    a = study.recipe(plan, "iam")
    b = study.recipe(plan, "iam-m90")
    assert b["training"]["input_aware_muon"].pop("momentum") == 0.9
    assert a == b
    args = training_arguments(a, 4)
    assert args["gradient_accumulation_steps"] == 64 and args["generation_batch_size"] == 256
    assert args["lr_scheduler_type"] == "constant" and args["learning_rate"] == 1e-5
    assert args["max_steps"] == args["save_steps"] == 100 and args["save_only_model"]
    assert a["training"]["snapshot_steps"] == "32"
    assert a["data"]["dev_question_ids"] == plan["screen_dev"] + plan["evaluation"]
    assert study.recipe(plan, "eval")["data"]["dev_question_ids"] == plan["evaluation"]


def test_prepare_rejects_an_unplanned_split(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "design", lambda base: example())
    with pytest.raises(ValueError, match="reproduce frozen plan"):
        study.prepare(tmp_path, None)
    assert not (tmp_path / "plan.json").exists()


def test_worker_passes_momentum_and_four_rank_checks(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "frozen", lambda root: example())

    def check(args, callbacks, local_base):
        assert args[args.index("--iam-momentum") + 1] == "0.9"
        assert "--iam-share-metrics" in args and "--iam-cpu-state" in args
        assert local_base
        clock, probe = callbacks
        assert clock.horizon == 100
        probe.on_train_begin(
            SimpleNamespace(world_size=4, gradient_accumulation_steps=64),
            SimpleNamespace(is_world_process_zero=False),
            None,
            None,
        )
        with pytest.raises(ValueError):
            probe.on_train_begin(SimpleNamespace(world_size=2, gradient_accumulation_steps=32), None, None, None)

    monkeypatch.setattr(study.train, "main", check)
    study.worker(tmp_path, "iam-m90")


def test_confirmation_training_receipt_checks_native_history_and_token_plan(tmp_path):
    plan = example()
    dest = tmp_path / "iam"
    for subdir in study.CHECKPOINTS.values():
        path = dest / subdir
        path.mkdir(parents=True)
        (path / "model.safetensors").write_bytes(subdir.encode())
    write_json(dest / "run.json", manifest(study.recipe(plan, "iam")))
    history = [
        dict(
            step=i,
            loss=0,
            grad_norm=1,
            reward=0,
            reward_std=0,
            learning_rate=1e-5,
            num_tokens=i * 768,
            **{"completions/mean_length": 1},
        )
        for i in range(1, 101)
    ]
    metrics = dict(global_step=100, log_history=history)
    write_json(dest / "metrics.json", metrics)
    path = dest / study.CHECKPOINTS[100] / "trainer_state.json"
    write_json(path, metrics)
    files = study.verify_training(dest, plan)
    assert files["32"]["model.safetensors"] != files["100"]["model.safetensors"]
    plan["prompt_tokens"][99] += 1
    with pytest.raises(ValueError, match="Prompt totals"):
        study.verify_training(dest, plan)
    history[76]["reward"] = 1
    write_json(path, metrics)
    with pytest.raises(ValueError, match="trainer history"):
        study.verify_training(dest, example())
    history[76]["reward"] = 0
    del history[76]["num_tokens"]
    write_json(path, metrics)
    with pytest.raises(ValueError, match="trainer history"):
        study.verify_training(dest, example())


def test_costs_reject_wrong_rollout_or_clock():
    logged = dict(loss=0, reward=0, reward_std=0, grad_norm=1, learning_rate=1e-5)
    metrics = dict(log_history=[dict(logged, num_tokens=768, **{"completions/mean_length": 1})])
    row = dict(
        logged,
        step=1,
        tokens=768,
        generated=256,
        elapsed=3,
        seconds=3,
        refresh=True,
        ranks=4,
        optimizer_seconds=1,
        mfu=mfu(768, 7568405504, 3, 4, 756.5),
        device="NVIDIA H100 PCIe",
    )
    assert costs("iam", [row], metrics, 4)["tokens_per_second"] == 192
    for field in ("tokens", "generated", "refresh", "learning_rate", "elapsed", "mfu"):
        with pytest.raises(ValueError):
            costs("iam", [dict(row, **{field: 0})], metrics, 4)


def test_score_checks_evaluation_artifacts_without_repeating_work(tmp_path, monkeypatch):
    files = {"model.safetensors": "fixture"}
    cfg = study.recipe(example(), "eval")
    write_json(tmp_path / "eval-local.json", dict(envs=dict(kk=cfg)))
    path = tmp_path / "dev" / "iam" / "raw-32"

    def run(cmd, env, check):
        assert env["CUDA_VISIBLE_DEVICES"] == "3,1" and env["VLLM_USE_FLASHINFER_SAMPLER"] == "0"
        assert cmd[cmd.index("--output") + 1] == str(path) and check
        path.mkdir(parents=True)
        write_json(
            path / "evaluation.json",
            dict(
                model=dict(path=cmd[cmd.index("--model") + 1], files=files), config=cfg, disable_custom_all_reduce=True
            ),
        )
        write_json(path / "summary.json", dict(questions=900))

    monkeypatch.setattr(study.subprocess, "run", run)
    study.score(tmp_path, "iam", 32, ["3", "1"], files)
    assert json.loads((path / "duration.json").read_text())["seconds"] > 0
    with pytest.raises(ValueError, match="Scored a different"):
        study.score(tmp_path, "iam", 32, ["3", "1"], {})
