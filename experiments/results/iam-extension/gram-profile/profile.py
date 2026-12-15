"""Verify staged Gram timings and summarize one-second per-training-step telemetry."""

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from experiments.iam_extension.sweep import window
from experiments.knights_knaves_outcomes import write_table

root = Path(__file__).parent


def load(name):
    return [json.loads(s) for s in (root / name).read_text().splitlines() if s.startswith("{")]


def pressure(label, samples):
    start, end = samples[0], samples[-1]
    elapsed = end["elapsed"] - start["elapsed"]
    assert abs(elapsed - (len(samples) - 1)) < 1
    assert all(len(r["gpu"]) == 4 for r in samples)
    gpu = [g for r in samples for g in r["gpu"]]
    result = dict(
        window=label,
        seconds=elapsed,
        gpu_activity_pct=mean(g[0] for g in gpu),
        gpu_memory_active_pct=mean(g[1] for g in gpu),
        mean_watts=mean(g[2] for g in gpu),
        pcie_rx_KBps=mean(g[3] for g in gpu),
        pcie_tx_KBps=mean(g[4] for g in gpu),
    )
    for k in ("cpu_some", "cpu_full", "io_some", "io_full", "memory_some", "memory_full"):
        result[k + "_pct"] = (end[k] - start[k]) / (elapsed * 1e4)
    result["mean_cpu_cores"] = (end["cpu_usec"] - start["cpu_usec"]) / (elapsed * 1e6)
    return result


def grpo():
    """One refresh and two ordinary updates per independent trainer process."""
    rows = []
    for chunk in (1, 16):
        policy = json.loads((root / f"final-{chunk}.json").read_text())
        actual = json.loads((root / f"measurements-{chunk}.json").read_text())
        assert [r["step"] for r in actual] == [1, 2, 3] and policy["steps"] == 3
        assert [r["tokens"] - r["generated"] for r in actual] == [17728, 17248, 17384]
        for label, block in [("refresh", actual[:1]), ("ordinary", actual[1:]), ("all", actual)]:
            elapsed = sum(r["seconds"] for r in block)
            tokens = sum(r["tokens"] for r in block)
            generated = sum(r["generated"] for r in block)
            rows.append(
                dict(
                    chunk=chunk,
                    window=label,
                    seconds=elapsed,
                    optimizer_seconds=sum(r["optimizer_seconds"] for r in block),
                    tokens=tokens,
                    generated=generated,
                    tokens_per_s=tokens / elapsed,
                    generated_per_s=generated / elapsed,
                    mfu_pct=100 * sum(r["mfu"] * r["seconds"] for r in block) / elapsed,
                    allocated_gib=max(r["allocated_gib"] for r in block),
                    policy_sha256=policy["policy_sha256"],
                )
            )
    write_table(root / "grpo.tsv", rows)


def summarize():
    fixed = load("fixed.jsonl")
    assert [r["layer"] for r in fixed] == [0, 17, 35]
    assert all(r["tokens"] == 17446 and r["exact"] and r["changed"] > 0 and r["width"] == 9728 for r in fixed)
    rows = load("gram.txt")
    assert len(rows) == 48 and all(r["exact"] for r in rows)
    assert len({(r["width"], r["chunk"], r["repeat"]) for r in rows}) == 48
    timings = []
    for width in (9728, 12288, 4096):
        for chunk in (1, 4, 8, 16):
            group = [r for r in rows if r["width"] == width and r["chunk"] == chunk and r["repeat"]]
            assert {r["repeat"] for r in group} == {1, 2, 3}
            elapsed = median(r["seconds"] for r in group)
            if chunk == 1:
                baseline = elapsed
            timings.append(
                dict(
                    width=width,
                    chunk=chunk,
                    median_s=elapsed,
                    relative_speed=baseline / elapsed,
                    max_extra_gpu_bytes=max(r["extra_gpu_bytes"] for r in group),
                )
            )
    write_table(root / "layers.tsv", timings)
    by_step = defaultdict(list)
    for record in load("4b-full.jsonl"):
        by_step[record["latest"] + 1].append(record)
    steps = load("4b-steps.jsonl")
    steady = steps[1:]
    assert [r["step"] for r in steps] == list(range(113, steps[-1]["step"] + 1))
    assert steps[0]["refresh"] and not any(r["refresh"] for r in steady)
    assert all(abs(len(by_step[r["step"]]) - r["seconds"]) < 2 for r in steady)
    sample = [s for r in steady for s in by_step[r["step"]]]
    write_table(
        root / "pressure.tsv",
        [
            pressure("4B refresh tail", by_step[113]),
            pressure("4B ordinary", sample),
            pressure("8B AdamW reference", load("adamw-full.jsonl")),
        ],
    )
    table = []
    for run in (steps[:1], steady):
        w = window(run)
        table.append(dict(**w, tokens_per_s=w["tokens"] / w["seconds"], generated_per_s=w["generated"] / w["seconds"]))
    write_table(root / "updates.tsv", table)


if __name__ == "__main__":
    summarize()
    grpo()
