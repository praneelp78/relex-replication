"""Checks for the 8B group-size and learning-rate screen."""

import json
from types import SimpleNamespace

import pytest

from experiments.iam_extension import group_rate as grid
from experiments.iam_extension.clock import UpdateClock, mfu
from experiments.iam_extension.run import manifest
from experiments.iam_extension.sweep import write_json
from relex_replication.train import prepare_output, training_arguments


def test_fresh_scratch_does_not_bypass_overwrite_guard(tmp_path):
    dest, local = tmp_path / "shared", tmp_path / "local"
    grid.fresh_output(dest, local, tmp_path / "base", {})
    prepare_output({}, "kk", 4, local, None)
    for name in ("resume", "trajectory"):
        (local / name).mkdir()
        assert (dest / name).samefile(local / name)
    with pytest.raises(ValueError, match="already started"):
        prepare_output({}, "kk", 4, local, None)


def split():
    return dict(screen_dev=[str(i) for i in range(320)], evaluation=[str(i) for i in range(320, 1220)])


def test_paired_tests_wait_for_complete_screen_and_exclude_controls():
    rows = [
        dict(arm=arm, step=step, cell=cell, repairs=0, regressions=0)
        for arm in grid.ARMS for step in grid.SAVES for cell in grid.CELLS
    ]
    rows[-1]["repairs"] = 10
    grid.adjust_comparisons(rows[:-1])
    assert all("p_exact" not in r for r in rows)
    grid.adjust_comparisons(rows)
    assert rows[-1]["p_exact"] == 2 / 1024
    assert rows[-1]["p_holm"] == 16 * 2 / 1024
    for row in rows[:-1]:
        if row["step"] == 25 or row["cell"] == "g8-lr1e-05":
            assert row["p_exact"] is None and row["p_holm"] is None
        else:
            assert row["p_exact"] == row["p_holm"] == 1


def test_equal_budgets_and_orthogonal_controls():
    assert len(grid.CELLS) == 9
    for g, lr in grid.CELLS.values():
        configs = [grid.recipe(split(), arm, g, lr) for arm in grid.ARMS]
        for cfg in configs:
            args = training_arguments(cfg, 4)
            assert args["gradient_accumulation_steps"] == 64
            assert args["num_generations"] == g and args["learning_rate"] == lr
            assert args["max_steps"] == 50 and args["generation_batch_size"] == 256
            assert cfg["data"]["train_rows"] == 3280 >= 50 * 256 // g
            assert len(cfg["data"]["dev_question_ids"]) == 1220
            assert args["save_steps"] == 50 and cfg["training"]["snapshot_steps"] == "25"
        assert configs[0]["training"].pop("input_aware_muon")["share_metrics"]
        assert configs[1]["training"].pop("adamw_cpu_state")
        assert configs[0] == configs[1]


@pytest.mark.parametrize("arm", grid.ARMS)
def test_alignment_checks_every_update(tmp_path, arm):
    cfg = grid.recipe(split(), arm, 4, 5e-6)
    write_json(tmp_path / "run.json", manifest(cfg))
    history, timing = [], []
    for step in range(1, 51):
        r = dict(step=step, reward=0.5, reward_std=0.5, loss=0.0, grad_norm=1.0, learning_rate=5e-6)
        history.append(dict(r, num_tokens=768 * step, frac_reward_zero_std=0.5, **{"completions/mean_length": 1}))
        timing.append(
            dict(
                r,
                generated=256,
                tokens=768,
                seconds=2,
                elapsed=step * 2,
                optimizer_seconds=1,
                refresh=arm == "iam" and step % 16 == 1,
                ranks=4,
                device="NVIDIA H100 PCIe",
                mfu=mfu(768, 7568405504, 2, 4, 756.5),
            )
        )
    write_json(tmp_path / "trainer_state.json", dict(global_step=50, log_history=history))
    (tmp_path / "timing.jsonl").write_text("".join(json.dumps(r) + "\n" for r in timing))
    assert grid.verify(tmp_path, cfg, [512] * 50, arm, 101)["generated"] == 12800
    with pytest.raises(ValueError, match="Wrong prompts"):
        grid.verify(tmp_path, cfg, [512] * 49 + [511], arm, 101)
    if arm == "adamw":
        clock = UpdateClock(tmp_path / "timing.jsonl", 0, 50, adamw=True)
        blank = SimpleNamespace(state={}, param_groups=[{"params": [1]}])
        clock.check_optimizer(blank, 0)
        with pytest.raises(ValueError, match="moment"):
            clock.check_optimizer(blank, 1)
