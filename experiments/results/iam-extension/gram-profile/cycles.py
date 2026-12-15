"""Summarize twenty 16-update IAM cycles after a single warm-up update."""

import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean, median

d = Path(__file__).resolve().parent
timing = d / "cycles.jsonl"
pre, *rows = [json.loads(line) for line in timing.read_text().splitlines()]
assert pre["step"] == 11 and [r["step"] for r in rows] == list(range(12, 332))
for r in rows:
    assert r["tokens"] - r["generated"] == r["planned_prompt_tokens"]
    assert (r["ranks"], r["params"], r["peak_tflops"]) == (4, 3633511936, 756.5)
    assert math.isclose(
        r["mfu"],
        8 * r["params"] * r["tokens"] / (4 * r["peak_tflops"] * 1e12 * r["seconds"]),
    )
    assert r["refresh"] == ((r["step"] - 1) % 16 == 0)
    assert 0 < r["optimizer_seconds"] < r["seconds"]


def summary(name, data, wall=None):
    total = sum(r["seconds"] for r in data)
    t = total if wall is None else wall
    weighted = sum(r["mfu"] * r["seconds"] for r in data)
    return {
        "type": name,
        "steps": len(data),
        "seconds": t,
        "mean_seconds": t / len(data),
        "mean_optimizer_seconds": mean(r["optimizer_seconds"] for r in data),
        "mean_generated": mean(r["generated"] for r in data),
        "tokens_per_second": sum(r["tokens"] for r in data) / t,
        "generated_per_second": sum(r["generated"] for r in data) / t,
        "mfu_pct": 100 * weighted / t,
    }


ordinary = [r for r in rows if not r["refresh"]]
refresh = [r for r in rows if r["refresh"]]
gap = []
for i in range(0, len(rows), 16):
    block = rows[i : i + 16]
    (x,) = [r for r in block if r["refresh"]]
    other = [r for r in block if not r["refresh"]]
    extra = x["seconds"] - mean(r["seconds"] for r in other)
    optim = x["optimizer_seconds"] - mean(r["optimizer_seconds"] for r in other)
    gap.append((extra, optim))
assert len(gap) == 20
wall = rows[-1]["elapsed"] - pre["elapsed"]
summaries = [
    summary("ordinary", ordinary),
    summary("refresh", refresh),
    summary("all", rows),
    summary("wall", rows, wall),
]
diff = sum(g[0] for g in gap)
print(
    "extra seconds per refresh",
    diff / 20,
    "fraction outside optimizer",
    1 - sum(g[1] for g in gap) / diff,
    file=sys.stderr,
)
print(
    "excess over ordinary",
    diff / wall,
    "projected relative rate if all excess removed",
    wall / (wall - diff),
    file=sys.stderr,
)
for name, ref in (("ordinary", False), ("with-refresh", True)):
    windows = [rows[i : i + 5] for i in range(len(rows) - 4)]
    times = [sum(x["seconds"] for x in w) for w in windows if any(r["refresh"] for r in w) == ref]
    print(
        name,
        len(times),
        "overlapping five-step windows, median seconds",
        median(times),
        file=sys.stderr,
    )
w = csv.DictWriter(sys.stdout, fieldnames=list(summaries[0]), delimiter="\t", lineterminator="\n")
w.writeheader()
w.writerows(summaries)
