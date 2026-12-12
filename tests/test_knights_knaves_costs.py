import statistics

import pytest

from experiments.knights_knaves_costs import account, blocks
from experiments.knights_knaves_refresh import compare
from experiments.knights_knaves_training_accuracy import compatible_assignments, summarize


def test_scorable_and_correct_counts_can_move_in_opposite_directions():
    # Both reward histograms have the same first two moments.
    for rewards in ([-3] * 14 + [-0.5] * 96, [-1] * 105 + [3] * 5):
        pairs = compatible_assignments(len(rewards), statistics.mean(rewards), statistics.stdev(rewards))
        assert pairs == [(0, 96), (5, 5)]
        row = summarize("example", [(1, 110, pairs), (2, 4, [(1, 3)])])
        assert (row["correct_min"], row["correct_max"]) == (1, 6)
        assert (row["scorable_min"], row["scorable_max"]) == (8, 99)


def metrics(step, rewards):
    return {
        "step": step,
        "reward": statistics.mean(rewards),
        "reward_std": statistics.stdev(rewards),
        "grad_norm": 0.5,
        "completions/mean_length": 3.0,
        "num_tokens": 20 * step,
    }


def console(*entries):
    lines = ["0/3 [00:00<?, ?it/s]"]
    for seconds, row in entries:
        lines.append(f"{row['step']}/3 [00:{seconds:02d}<00:01, 1s/it]")
        lines.append(str({key: format(value, ".4g") for key, value in row.items()}))
    return "\n".join(lines)


def test_preempted_work_counts_toward_cost_only():
    training = dict(completions_per_update=4, grpo=dict(max_steps=3, generation_batch_size=4))
    run = dict(env="kk", config=dict(training=training))
    rows = [metrics(i, [-3, -1, -0.5, 3]) for i in range(1, 4)]
    state = dict(global_step=3, max_steps=3, log_history=rows)
    restored = dict(global_step=1, max_steps=3, log_history=rows[:1])
    discarded = metrics(2, [3] * 4)
    first = console((5, rows[0]), (13, discarded))
    resumed = console((4, rows[1]), (10, rows[2]))
    updates = account(run, state, resumed, preemption=(first, restored))
    assert [row["retained_seconds"] for row in updates] == [5, 4, 6]
    (summary,) = blocks(updates, 4)
    assert summary["sampled_completions"] == 12
    assert summary["correct_min"] == summary["correct_max"] == 3
    assert summary["generated_tokens"] == 36 and summary["prompt_tokens"] == 24
    assert summary["discarded_completions"] == 4 and summary["discarded_seconds"] == 8
    assert summary["elapsed_seconds"] == 23 and summary["h100_hours"] == pytest.approx(23 * 4 / 3600)

    with pytest.raises(ValueError, match="prefix"):
        account(run, state, resumed, preemption=(first, {**restored, "log_history": [discarded]}))
    wrong = console((4, discarded), (10, rows[2]))
    with pytest.raises(ValueError, match="reward at update 2"):
        account(run, state, wrong, preemption=(first, restored))
    with pytest.raises(ValueError, match="missing metrics"):
        account(run, state, resumed, preemption=(first.rsplit("\n", 1)[0], restored))

    uninterrupted = console((5, rows[0]), (9, rows[1]), (15, rows[2]))
    direct = account(run, state, uninterrupted)
    assert [r["retained_seconds"] for r in direct] == [5, 4, 6]
    assert all(r["discarded_seconds"] == r["discarded_completions"] == 0 for r in direct)
    assert not any(r["metric_refresh"] for r in direct)

    training["input_aware_muon"] = {"refresh": 2}
    iam = account(run, state, resumed, preemption=(first, restored))
    assert [r["metric_refresh"] for r in iam] == [1, 0, 1]
    # Charge all eight lost seconds but compare the accepted updates on their own clocks.
    final = compare(iam, direct, 4)[-1]
    assert final["refresh_interval_seconds"] == 11
    assert final["iam_excluding_refresh_h100_hours"] == pytest.approx((8 + 4) * 4 / 3600)
    assert final["adamw_h100_hours"] == pytest.approx(15 * 4 / 3600)
    assert final["nonrefresh_iam_slower"] == 0
    with pytest.raises(ValueError, match="update 1"):
        compare(direct, iam, 4)
    with pytest.raises(ValueError, match="update 2"):
        compare(iam, [direct[0], direct[2]], 4)


def test_nonrefresh_cost_with_shorter_answers():
    baseline = dict(completions=4, prompt_tokens=12, generated_tokens=10,
                    retained_seconds=8, discarded_seconds=0, metric_refresh=0)
    adam = [dict(baseline, update=i) for i in (1, 2)]
    iam = [dict(row, generated_tokens=7, retained_seconds=9) for row in adam]
    iam[0]["metric_refresh"] = 1
    first, second = compare(iam, adam, 4)
    assert first["nonrefresh_iam_slower_with_fewer_tokens"] == 0
    assert second["nonrefresh_iam_slower_with_fewer_tokens"] == 1
    adam[1]["prompt_tokens"] += 1
    with pytest.raises(ValueError, match="update 2"):
        compare(iam, adam, 4)
