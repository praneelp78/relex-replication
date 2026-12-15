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
    callback.on_train_begin(args, state, model)
    for i in range(1, 4):
        for p in model.parameters():
            p.grad = torch.ones_like(p)
        callback.on_pre_optimizer_step(args, state, model)
        with torch.no_grad():
            for p in model.parameters():
                p.sub_(0.003)
        state.global_step = i
        callback.on_step_end(args, state, model)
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
        callback.on_log(args, state, logs)
    assert callback.metrics["descent_cos"] == pytest.approx(1)
    assert callback.metrics["prior_cos"] == pytest.approx(1)
    with pytest.raises(ValueError, match="prompt"):
        callback.on_log(args, state, logs)
