"""Reconcile the first 500 fresh IAM updates with both historical 4B runs."""

import csv
import math
from pathlib import Path
from statistics import median

from experiments.knights_knaves_outcomes import write_table
from experiments.knights_knaves_training_accuracy import compatible_histograms

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1] / "4b-kk"
# The first ten updates were a separate job. Its last progress reading was
# 27:02 after the checkpoint write, versus 26:29 when the update completed.
SEED_SAVE = 33


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def load():
    result = {"fresh_iam": read(HERE / "fresh.tsv")}
    for name in ("iam", "adamw"):
        result[name] = read(OLD / name / "training-updates.tsv")
    for name, rows in result.items():
        assert len(rows) == 500
        previous = 0
        for i, r in enumerate(rows, 1):
            assert int(r["update"]) == i
            assert r["prompt_tokens"] == result["iam"][i - 1]["prompt_tokens"]
            if name == "fresh_iam":
                if i == 11:
                    previous = 0
                clock = int(r["trainer_clock"])
                assert abs(clock - float(r["elapsed"])) < 7
                assert 0 < float(r["optimizer"]) < float(r["active"])
                r["seconds"] = clock - previous + (SEED_SAVE if i == 11 else 0)
                previous = clock
            else:
                assert int(r["completions"]) == 256 and int(r["discarded_seconds"]) == 0
                assert int(r["metric_refresh"]) == (name == "iam" and i % 16 == 1)
                r["seconds"] = int(r["retained_seconds"])
            assert r["seconds"] > 0
            choices = compatible_histograms(256, float(r["mean"]), float(r["sample_std"]))
            r["lo"], r["hi"] = min(choices)[0], max(choices)[0]
            if name != "fresh_iam":
                assert r["lo"] == int(r["correct_min"]) and r["hi"] == int(r["correct_max"])
    return result


def summarize(name, rows):
    def total(key):
        return sum(int(r[key]) for r in rows)

    n = 256 * len(rows)
    seconds = total("seconds")
    tokens = total("prompt_tokens") + total("generated_tokens")
    refresh = [r for r in rows if name != "adamw" and int(r["update"]) % 16 == 1]
    return dict(
        run=name,
        first=int(rows[0]["update"]),
        last=int(rows[-1]["update"]),
        samples=n,
        seconds=seconds,
        h100_hours=seconds / 900,
        prompt_tokens=total("prompt_tokens"),
        generated_tokens=total("generated_tokens"),
        refresh_count=len(refresh),
        refresh_h100_hours=sum(r["seconds"] for r in refresh) / 900,
        tokens_per_second=tokens / seconds,
        generated_per_second=total("generated_tokens") / seconds,
        useful_mfu_pct=100 * 8 * 3633511936 * tokens / (seconds * 4 * 756.5e12),
        generated_per_sample=total("generated_tokens") / n,
        mean_reward=sum(float(r["mean"]) for r in rows) / len(rows),
        correct_min=total("lo"),
        correct_max=total("hi"),
        solve_min_pct=100 * total("lo") / n,
        solve_max_pct=100 * total("hi") / n,
    )


def main():
    runs = load()
    totals = [summarize(name, rows) for name, rows in runs.items()]
    assert [t["refresh_count"] for t in totals] == [32, 32, 0]
    assert [t["seconds"] for t in totals[1:]] == [62671, 24213]
    write_table(HERE / "totals.tsv", totals)
    blocks = [summarize(name, rows[i : i + 100]) for i in range(0, 500, 100) for name, rows in runs.items()]
    write_table(HERE / "blocks.tsv", blocks)
    windows = []
    # Use exactly the same update indices for all three runs. AdamW never refreshes.
    for include in (False, True):
        starts = [s for s in range(11, 497) if any(i % 16 == 1 for i in range(s, s + 5)) == include]
        # The progress reading for step i precedes its save. The next interval pays for it.
        no_save = [s for s in starts if all(i > 75 and i % 10 and i % 25 for i in range(s - 1, s + 4))]
        for name, rows in runs.items():
            times = {s: sum(r["seconds"] for r in rows[s - 1 : s + 4]) for s in starts}
            windows.append(
                dict(
                    run=name,
                    contains_iam_refresh=include,
                    windows=len(starts),
                    median_seconds=median(times.values()),
                    no_save_windows=len(no_save),
                    no_save_median_seconds=median(times[s] for s in no_save),
                )
            )
    assert sum(x["windows"] for x in windows if x["run"] == "fresh_iam") == 486
    write_table(HERE / "five.tsv", windows)
    fresh, old, adam = totals
    for r in totals:
        assert math.isfinite(r["mean_reward"])
        print(r["run"], r["h100_hours"], r["tokens_per_second"], r["useful_mfu_pct"])
    saving = old["h100_hours"] - fresh["h100_hours"]
    print(
        "Fraction of saving in refresh intervals",
        (old["refresh_h100_hours"] - fresh["refresh_h100_hours"]) / saving,
    )
    print(
        "Time reduction",
        saving / old["h100_hours"],
        "time ratio to AdamW",
        fresh["seconds"] / adam["seconds"],
    )
    print("No refresh charges", fresh["h100_hours"] - fresh["refresh_h100_hours"])
    volume = (fresh["prompt_tokens"] + fresh["generated_tokens"]) / (adam["prompt_tokens"] + adam["generated_tokens"])
    rate = fresh["tokens_per_second"] / adam["tokens_per_second"]
    assert math.isclose(volume / rate, fresh["seconds"] / adam["seconds"])
    print("Fresh IAM / AdamW volume and rate ratios", volume, rate)


if __name__ == "__main__":
    main()
