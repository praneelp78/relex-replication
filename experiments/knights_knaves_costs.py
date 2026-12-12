"""Reconcile clean Logic-RL solve counts with GRPO progress clocks, including preempted work."""

import argparse
import ast
import json
from pathlib import Path

from experiments.grpo_interval_timing import progress_times
from experiments.knights_knaves_outcomes import write_table
from experiments.knights_knaves_training_accuracy import compatible_correct_counts


def intervals(log, history, start, end, horizon, *, interrupted=False):
    """Validate one job's console records against the accepted part of its native history."""
    printed = [ast.literal_eval(line[line.index("{") :]) for line in log.splitlines() if "'reward_std'" in line]
    last = start + len(printed)
    if not end <= last <= horizon:
        raise ValueError("Log does not cover the expected updates")
    stop = last if interrupted else end
    times = progress_times(log, start + 1, stop, horizon)
    if times.get(0) != 0 or (times.keys() - {0}) != set(range(start + 1, last + 1)):
        raise ValueError("Unexpected progress clock or missing metrics")
    durations = []
    previous = 0
    for step in range(start + 1, end + 1):
        row = history[step - 1]
        observed = printed[step - start - 1]
        for key in ("reward", "reward_std", "grad_norm", "completions/mean_length", "num_tokens"):
            if float(observed[key]) != float(format(row[key], ".4g")):
                raise ValueError(f"Console and native state disagree on {key} at update {step}")
        durations.append(times[step] - previous)
        previous = times[step]
    return durations, stop - end, times[stop] - previous


def account(run, state, log, *, preemption=None):
    config = run["config"]["training"]
    batch = config["completions_per_update"]
    horizon = config["grpo"]["max_steps"]
    iam = config.get("input_aware_muon")
    end = state["global_step"]
    history = state["log_history"]
    if (
        run["env"] != "kk"
        or batch != config["grpo"]["generation_batch_size"]
        or state["max_steps"] != horizon
        or not 0 < end <= horizon
        or [row["step"] for row in history] != list(range(1, end + 1))
    ):
        raise ValueError("Inconsistent Knights and Knaves history or batch size")

    start = lost_steps = lost_seconds = 0
    durations = []
    if preemption is not None:
        old_log, restored = preemption
        start = restored["global_step"]
        if not 0 < start < end or restored["max_steps"] != horizon or restored["log_history"] != history[:start]:
            raise ValueError("Restored checkpoint is not the accepted history prefix")
        durations, lost_steps, lost_seconds = intervals(old_log, history, 0, start, horizon, interrupted=True)
    latest, _, _ = intervals(log, history, start, end, horizon)
    durations.extend(latest)

    updates = []
    total_tokens = 0
    for row, seconds in zip(history, durations, strict=True):
        step = row["step"]
        tokens = batch * row["completions/mean_length"]
        prompts = row["num_tokens"] - total_tokens - tokens
        if not tokens.is_integer() or not prompts.is_integer() or tokens < 0 or prompts <= 0:
            raise ValueError(f"Invalid token counts at update {step}")
        total_tokens = row["num_tokens"]
        counts = compatible_correct_counts(batch, row["reward"], row["reward_std"])
        # Charge the discarded tail once at the restart. Only accepted rows enter the accuracy denominator.
        restarted = start > 0 and step == start + 1
        updates.append(
            dict(
                update=step,
                completions=batch,
                mean=row["reward"],
                sample_std=row["reward_std"],
                correct_min=counts[0],
                correct_max=counts[-1],
                generated_tokens=int(tokens),
                prompt_tokens=int(prompts),
                retained_seconds=seconds,
                metric_refresh=int(iam is not None and (step - 1) % iam["refresh"] == 0),
                discarded_completions=lost_steps * batch if restarted else 0,
                discarded_seconds=lost_seconds if restarted else 0,
            )
        )
    return updates


def blocks(updates, gpus):
    rows = []
    for i in range(0, len(updates), 100):
        block = updates[i : i + 100]
        totals = {
            key: sum(r[key] for r in block)
            for key in (
                "correct_min",
                "correct_max",
                "generated_tokens",
                "prompt_tokens",
                "retained_seconds",
                "discarded_completions",
                "discarded_seconds",
            )
        }
        seconds = totals["retained_seconds"] + totals["discarded_seconds"]
        n = sum(r["completions"] for r in block)
        rows.append(
            dict(
                first_update=block[0]["update"],
                last_update=block[-1]["update"],
                sampled_completions=n,
                **totals,
                mean_training_reward=sum(r["mean"] for r in block) / len(block),
                mean_completion_length=totals["generated_tokens"] / n,
                elapsed_seconds=seconds,
                h100_hours=seconds * gpus / 3600,
            )
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "trainer", "log", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--preemption", type=Path, nargs=2, metavar=("INTERRUPTED_LOG", "RESTORED_STATE"))
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_bytes())
    prior = None
    if args.preemption:
        log_path, checkpoint = args.preemption
        prior = log_path.read_text(errors="replace"), json.loads(checkpoint.read_bytes())
    state = json.loads(args.trainer.read_bytes())
    data = account(manifest, state, args.log.read_text(errors="replace"), preemption=prior)
    # The top-level world size records the actual deployment. The recipe may request more ranks.
    summary = blocks(data, manifest["world_size"])
    args.output.mkdir(parents=True, exist_ok=True)
    write_table(args.output / "training-updates.tsv", data)
    write_table(args.output / "training-blocks.tsv", summary)
