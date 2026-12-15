"""Reconstruct update and pressure summaries for the unchanged 8B IAM continuation."""

import csv
import gzip
import hashlib
import json
import math
import runpy
from itertools import pairwise
from pathlib import Path
from statistics import mean, median

from experiments.iam_extension.clock import mfu, peak_tflops
from experiments.knights_knaves_outcomes import write_table
from experiments.knights_knaves_training_accuracy import compatible_histograms

HERE = Path(__file__).resolve().parent
pressure = runpy.run_path(str(HERE.parent / "gram-profile/profile.py"))["pressure"]


def load_steps():
    rows = [json.loads(s) for s in (HERE / "steps.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == list(range(501, 561))
    for r in rows:
        assert r["device"] == "NVIDIA H100 PCIe"
        assert (r["params"], r["ranks"], r["peak_tflops"]) == (7568405504, 4, peak_tflops(r["device"]))
        assert r["refresh"] == ((r["step"] - 1) % 16 == 0)
        assert 0 < r["optimizer_seconds"] < r["seconds"]
        assert r["tokens"] - r["generated"] == r["planned_prompt_tokens"]
        assert r["generated"] == 256 * r["completions/mean_length"]
        assert math.isclose(r["mfu"], mfu(r["tokens"], r["params"], r["seconds"], 4, r["peak_tflops"]))
    return {r["step"]: r for r in rows}


def summarize_pressure(clock):
    raw = gzip.decompress((HERE / "samples.jsonl.gz").read_bytes())
    assert hashlib.sha256(raw).hexdigest() == "5e47b3ced8029a6b0e10ade8b55ca22961503de4ed8cbbd5c30a6ca4eb493d31"
    samples = [json.loads(s) for s in raw.splitlines()]
    assert len(samples) == 2100 and samples[0]["latest"] == 544 and samples[-1]["latest"] >= 550
    counters = ("cpu_some", "io_some", "memory_some", "cpu_usec", "latest")
    for a, b in pairwise(samples):
        assert all(a[k] <= b[k] for k in counters)
        assert 0.9 < b["elapsed"] - a["elapsed"] < 1.1
    # The first update is already underway. Stop before the checkpoint after 550.
    for i in range(545, 551):
        dt = clock[i]["elapsed"] - clock[i - 1]["elapsed"]
        assert abs(dt - clock[i]["seconds"]) < 2
        n = sum(r["latest"] == i - 1 for r in samples)
        assert (0 < n < dt) if i == 545 else abs(n - dt) < 2
    windows = []
    for name, start, end in [("refresh_tail", 545, 545), ("ordinary", 546, 550)]:
        block = [r for r in samples if start <= r["latest"] + 1 <= end]
        row = pressure(name, block)
        row.update({f"device_{k}": mean(r["gpu"][k][0] for r in block) for k in range(4)})
        windows.append(row)
    write_table(HERE / "pressure.tsv", windows)
    print("Peak sampled cgroup memory.current in GiB", max(r["rss"] for r in samples) / 2**30)


def summarize(label, steps, wall=None):
    seconds = wall if wall is not None else sum(r["seconds"] for r in steps)
    return dict(
        window=label,
        updates=len(steps),
        seconds=seconds,
        seconds_per_step=seconds / len(steps),
        optimizer_per_step=mean(r["optimizer_seconds"] for r in steps),
        tokens_per_s=sum(r["tokens"] for r in steps) / seconds,
        generated_per_s=sum(r["generated"] for r in steps) / seconds,
        mfu_pct=100 * sum(r["mfu"] * r["seconds"] for r in steps) / seconds,
    )


def summarize_clocks(clock):
    steps = [clock[i] for i in range(513, 561)]
    wall = clock[560]["elapsed"] - clock[512]["elapsed"]
    refresh = [r for r in steps if r["refresh"]]
    regular = [r for r in steps if not r["refresh"]]
    assert [r["step"] for r in refresh] == [513, 529, 545]
    write_table(
        HERE / "timing.tsv",
        [
            summarize("545", [clock[545]]),
            summarize("546-550", [clock[i] for i in range(546, 551)]),
            summarize("refresh", refresh),
            summarize("ordinary", regular),
            summarize("all", steps),
            summarize("wall", steps, wall),
        ],
    )
    # Each complete cycle contributes one refresh and 15 ordinary updates.
    extra = mean(r["seconds"] for r in refresh) - mean(r["seconds"] for r in regular)
    opt = mean(r["optimizer_seconds"] for r in refresh) - mean(r["optimizer_seconds"] for r in regular)
    print(
        "Extra seconds per refresh, fraction outside optimizer, fraction of wall time",
        extra,
        1 - opt / extra,
        len(refresh) * extra / wall,
    )
    windows = [steps[i : i + 5] for i in range(len(steps) - 4)]
    for flag in (False, True):
        times = [sum(r["seconds"] for r in w) for w in windows if any(r["refresh"] for r in w) == flag]
        print("Refresh", flag, "five-step windows and median seconds", len(times), median(times))


def transfer_budget(tokens):
    # Distinct FP32 factors from checkpoint 550, after sharing Q/K/V and gate/up.
    widths = [4096] * 108 + [12288] * 36
    ranks, microbatches, max_length = 4, 64, 4096
    gib = 2**30
    gram = sum(4 * w**2 for w in widths) / gib
    assert gram == 27
    bf16_per_token = 2 * sum(widths) / gib
    rows = []
    for chunk in (1, 4, 8, 16):
        # Eager adds on CPU. Staging moves the total back once per chunk,
        # including the final reduction, plus two trips for buffered rows.
        d2h = ranks * gram * (microbatches // chunk)
        h2d = ranks * gram if chunk == 1 else d2h
        rows.append(
            dict(
                chunk=chunk,
                gram_d2h_gib=d2h,
                gram_h2d_gib=h2d,
                bf16_row_traffic_bound_gib=0 if chunk == 1 else 2 * tokens * bf16_per_token,
                bf16_pending_bound_gib=ranks * (chunk - 1) * max_length * bf16_per_token,
            )
        )
    write_table(HERE / "payload.tsv", rows)


def summarize_training(clock):
    with (HERE.parents[1] / "8b-kk/iam/training-updates.tsv").open() as f:
        rows = {int(r["update"]): r for r in csv.DictReader(f, delimiter="\t")}
    assert max(rows) == 500
    for step, r in clock.items():
        counts = compatible_histograms(256, r["reward"], r["reward_std"])
        rows[step] = dict(
            correct_min=min(counts)[0], correct_max=max(counts)[0], completions=256, generated_tokens=r["generated"]
        )
    out = []
    for first, last in [(441, 500), (501, 560), (481, 500), (501, 520), (521, 540), (541, 560)]:
        block = [rows[i] for i in range(first, last + 1)]
        n = sum(int(r["completions"]) for r in block)
        assert n == len(block) * 256
        out.append(
            dict(
                first=first,
                last=last,
                completions=n,
                correct_min=sum(int(r["correct_min"]) for r in block),
                correct_max=sum(int(r["correct_max"]) for r in block),
                tokens_per_completion=sum(int(r["generated_tokens"]) for r in block) / n,
            )
        )
    write_table(HERE / "training.tsv", out)


if __name__ == "__main__":
    clock = load_steps()
    summarize_pressure(clock)
    summarize_clocks(clock)
    summarize_training(clock)
    transfer_budget(clock[545]["tokens"])
