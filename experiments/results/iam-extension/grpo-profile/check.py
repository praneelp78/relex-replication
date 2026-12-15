"""Summarize the timed trial separately from comparisons that require hashing tensors."""

import json
import math
from itertools import combinations
from pathlib import Path

from experiments.iam_extension.gram_trace import differences
from experiments.knights_knaves_outcomes import write_table

ROOT = Path(__file__).parent
PHASES = ("rollout_and_prep", "policy_and_backward", "optimizer_and_scheduler")
PROMPTS = [17728, 17248, 17384, 17656, 17776, 17816]


def read(stem):
    return json.loads((ROOT / f"{stem}.json").read_text())


def compare():
    trials = read("trials")
    for a, b in combinations(trials, 2):
        x, y = read(a), read(b)
        changed = differences(x, y)
        row = dict(
            left=a,
            right=b,
            first_difference=changed[0] if changed else None,
            initial_equal=x["initial_policy"] == y["initial_policy"],
            final_equal=trials[a]["policy_sha256"] == trials[b]["policy_sha256"],
        )
        for k in ("gradients", "factor", "master", "policy"):
            row[f"first_{k}_equal"] = x["updates"][0][k] == y["updates"][0][k]
        for left, right in zip(x["updates"], y["updates"], strict=True):
            assert len(left["batches"]) == len(right["batches"]) == 32
            for k in ("prompts", "completions", "advantages"):
                row[f"step_{left['step']}_{k}_changed"] = sum(
                    lft[k] != rgt[k] for lft, rgt in zip(left["batches"], right["batches"], strict=True)
                )
        yield row


def summarize(label, rows):
    seconds = sum(r["seconds"] for r in rows)
    tokens = sum(r["tokens"] for r in rows)
    generated = sum(r["generated"] for r in rows)
    phases = {name: [r["profile"][name] for r in rows] for name in PHASES}
    pads = [r["profile"]["padding"] for r in rows]
    slots = sum(p["prompt_slots"] + p["completion_slots"] for p in pads)
    sorted_slots = sum(p["prompt_slots"] + p["sorted_completion_slots"] for p in pads)
    for name, intervals in [*phases.items(), ("all", sum(phases.values(), []))]:
        elapsed = sum(x["seconds"] for x in intervals)
        result = dict(window=label, phase=name, seconds=elapsed, share=elapsed / seconds)
        for k in ("cpu", "io", "memory"):
            result[f"psi_some_{k}"] = sum(x["seconds"] * x["psi_some"][k] for x in intervals) / elapsed
        if name == "all":
            assert math.isclose(seconds, elapsed)
            result.update(
                tokens=tokens,
                generated=generated,
                tokens_per_s=tokens / seconds,
                generated_per_s=generated / seconds,
                useful_mfu=sum(r["seconds"] * r["mfu"] for r in rows) / seconds,
                slots=slots,
                masked_fraction=1 - tokens / slots,
                sorted_slots=sorted_slots,
                slot_reduction=1 - sorted_slots / slots,
            )
        yield result


def main():
    rows = read("measurements")
    assert len(rows) == 6
    for i, r in enumerate(rows):
        assert r["step"] == i + 1
        p = r["profile"]["padding"]
        assert p["prompt_tokens"] == PROMPTS[i] == r["tokens"] - r["generated"]
        assert r["generated"] == p["completion_tokens"] <= p["sorted_completion_slots"] <= p["completion_slots"]
        assert math.isclose(sum(r["profile"][k]["seconds"] for k in PHASES), r["seconds"])
        assert math.isclose(r["mfu"], 8 * 3633511936 * r["tokens"] / (r["seconds"] * 756.5e12))
    phases = [*summarize("refresh_1", rows[:1]), *summarize("ordinary_2_6", rows[1:])]
    write_table(ROOT / "phases.tsv", [r for r in phases if r["phase"] != "all"])
    write_table(ROOT / "totals.tsv", [r for r in phases if r["phase"] == "all"])
    write_table(ROOT / "comparisons.tsv", list(compare()))


if __name__ == "__main__":
    main()
