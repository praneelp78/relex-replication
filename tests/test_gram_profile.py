import json
from types import SimpleNamespace

import pytest
import torch

from experiments.iam_extension.gram_profile import PhaseProfile, interval, padding, pressure
from experiments.iam_extension.gram_trial import Clock
from relex_replication.train import trim_completion_padding


def microbatch(lengths):
    return trim_completion_padding(
        dict(
            prompt_mask=torch.tensor([[0, 1, 1], [1, 1, 1]]),
            completion_mask=(torch.arange(300) < torch.tensor(lengths)[:, None]).long(),
        )
    )


def test_slot_projection_respects_completion_cap_and_trim_rounding():
    batches = [microbatch([5, 300]), microbatch([128, 130])]
    masks = [(b["prompt_mask"], b["completion_mask"]) for b in batches]
    assert padding(masks) == dict(
        prompt_tokens=10,
        completion_tokens=563,
        prompt_slots=12,
        completion_slots=2 * (300 + 256),
        sorted_completion_slots=2 * (128 + 300),
    )
    assert [c.size(1) for _, c in masks] == [300, 256]


def test_pressure_uses_some_and_preserves_unknowns(tmp_path):
    path = tmp_path / "cpu.pressure"
    path.write_text("some avg10=1.00 total=5000\nfull avg10=0.00 total=0\n")
    a = pressure(tmp_path)
    path.write_text("some avg10=1.00 total=105000\n")
    b = pressure(tmp_path)
    assert interval((1, a), (3, b))["psi_some"] == {"cpu": 0.05, "io": None, "memory": None}
    assert interval((1, b), (3, a))["psi_some"]["cpu"] is None
    assert pressure(None) == dict.fromkeys(["cpu", "io", "memory"])


def test_profile_clock_reconciles_phases_masks_and_logged_tokens(tmp_path, monkeypatch):
    for key in ("synchronize", "reset_peak_memory_stats", "max_memory_allocated", "max_memory_reserved"):
        monkeypatch.setattr(torch.cuda, key, lambda: 0)
    phases = PhaseProfile()
    phases.group = None
    clock = Clock(tmp_path, 4, phases)
    clock.params, clock.peak = 100, 989.5
    args = SimpleNamespace(gradient_accumulation_steps=2)
    state = SimpleNamespace(global_step=1)
    clock.on_step_begin(args, state, None)
    phases.observe(microbatch([5, 300]))
    phases.observe(microbatch([128, 130]))
    clock.on_pre_optimizer_step(args, state, None)
    clock.on_step_end(args, state, None)
    logs = dict(num_tokens=573, reward=1, reward_std=0, grad_norm=1.2, loss=0)
    logs["completions/mean_length"] = 563 / 4
    clock.on_log(args, state, None, logs)
    (row,) = json.loads((tmp_path / "measurements.json").read_text())
    p = row["profile"]
    assert p["optimizer_and_scheduler"]["seconds"] == row["optimizer_seconds"]
    assert sum(p[k]["seconds"] for k in p if k != "padding") == pytest.approx(row["seconds"])
    assert p["padding"]["completion_tokens"] == row["generated"]
    assert not phases.masks
    logs["num_tokens"] += 574
    with pytest.raises(ValueError, match="disagree"):
        clock.on_log(args, state, None, logs)
