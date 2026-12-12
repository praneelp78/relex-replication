import statistics

import pytest

from experiments.knights_knaves_costs import account, blocks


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
