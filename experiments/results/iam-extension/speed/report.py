"""Recompute matched GRPO timings and verify the two selections from per-update logs."""

import csv
import json
import math
import subprocess
from pathlib import Path
from statistics import mean

from experiments.iam_extension.sweep import choose, summarize, window
from experiments.knights_knaves_outcomes import write_table

root = Path(__file__).parent
with (root / "prompts.tsv").open() as f:
    prompts = {int(r["step"]): int(r["prompt_tokens"]) for r in csv.DictReader(f, delimiter="\t")}


def load(size, name):
    path = root / size / f"{name}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for r in rows:
        assert r["tokens"] - r["generated"] == prompts[r["step"]]
        assert r["generated"] == r["completions/mean_length"] * 256
        assert r["learning_rate"] == (1e-5 if size == "8b" else 1e-6)
        assert r["refresh"] == (r["step"] % 16 == 1)
        assert r["ranks"] == 4 and r["peak_tflops"] == 756.5
        assert all(math.isfinite(r[k]) for k in ("reward", "reward_std", "loss", "grad_norm", "seconds"))
        assert math.isclose(r["mfu"], 8 * r["params"] * r["tokens"] / (4 * 756.5e12 * r["seconds"]))
    return rows


def throughput(w):
    return dict(**w, tokens_per_s=w["tokens"] / w["seconds"], h100_hours=w["seconds"] * 4 / 3600)


windows, cycles, chart = [], [], []
for size in ("4b", "8b"):
    decision = json.loads((root / size / "winner.json").read_text())
    reports = []
    for trial in decision["trials"]:
        name = trial["name"]
        rows = load(size, name)
        measured = summarize(rows, size)
        assert all(trial[k] == v for k, v in measured.items())
        reports.append(trial)
        regular = [r for r in rows[1:] if not r["refresh"]]
        (refresh,) = [r for r in rows[1:] if r["refresh"]]

        def cycle(key, regular=regular, refresh=refresh):
            return 15 * mean(r[key] for r in regular) + refresh[key]

        for kind in ("ordinary", "with_refresh"):
            windows.append(dict(size=size, variant=name, window=kind, **throughput(measured[kind])))
        rate = measured["tokens_per_second"]
        cycles.append(
            dict(
                size=size,
                variant=name,
                projected=int(len(regular) != 15),
                ordinary_n=len(regular),
                ordinary_mean_s=mean(r["seconds"] for r in regular),
                refresh_s=refresh["seconds"],
                seconds=cycle("seconds"),
                optimizer_seconds=cycle("optimizer_seconds"),
                generated=cycle("generated"),
                tokens=cycle("tokens"),
                tokens_per_s=rate,
                mfu_pct=100 * rate * 8 * refresh["params"] / (4 * refresh["peak_tflops"] * 1e12),
                time_reduction_pct=100 * (1 - cycle("seconds") / reports[0]["cycle_seconds"]),
                throughput_gain_pct=100 * (rate / reports[0]["tokens_per_second"] - 1),
                pilot_elapsed_h100_hours=measured["elapsed"] * 4 / 3600,
                peak_reserved_gib=measured["reserved_gib"],
                selected=int(name == decision["name"]),
            )
        )
    assert decision == dict(**choose(reports), trials=reports)
    for kind, label in (("ordinary", "ordinary"), ("with_refresh", "with refresh")):
        chart.append(
            dict(
                Window=f"{size.upper()} {label}",
                Baseline=reports[0][kind]["seconds"],
                Selected=decision[kind]["seconds"],
            )
        )

seed = load("4b", "seed")
partial = load("8b", "batch2")
prod = load("4b", "production")
assert [r["step"] for r in seed + prod] == list(range(1, 92))
assert [r["step"] for r in partial] == list(range(501, 513))
print("Excluded 8B microbatch 2, ordinary seconds", window(partial[-5:])["seconds"])
print("4B seed and production H100-hours", seed[-1]["elapsed"] / 900, prod[-1]["elapsed"] / 900)
production = []
for start in range(1, 81, 16):
    w = window(prod[start : start + 16])
    wall = prod[start + 15]["elapsed"] - prod[start - 1]["elapsed"]
    production.append(dict(**throughput(w), wall_seconds=wall, wall_h100_hours=wall / 900))
print("4B cycles", throughput(window(prod[1:])), "mean wall", mean(r["wall_seconds"] for r in production))
for name, table in [
    ("matched-five", windows),
    ("matched-cycles", cycles),
    ("production", production),
    ("chart", chart),
]:
    write_table(root / f"{name}.tsv", table)
subprocess.run(
    [
        "kuva",
        "bar",
        str(root / "chart.tsv"),
        "--header",
        "--label-col",
        "Window",
        "--y",
        "Baseline,Selected",
        "--palette",
        "wong",
        "--bar-width",
        "0.72",
        "--title",
        "The largest time savings came on covariance refreshes",
        "--subtitle",
        "Knights and Knaves   ·   Four H100 PCIe GPUs   ·   256 completions per update",
        "--y-label",
        "Seconds for five updates",
        "--y-min",
        "0",
        "--y-max",
        "2400",
        "--width",
        "950",
        "--height",
        "415",
        "-o",
        str(root / "speed.png"),
    ],
    check=True,
)
