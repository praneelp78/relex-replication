"""Bound fully correct sampled answers using the four Logic-RL rewards and logged moments."""
import argparse
import csv
import subprocess
from collections import defaultdict
from pathlib import Path


def compatible_histograms(n, mean, sample_std):
    """Return (correct, wrong, missing, invalid) counts compatible with the reward moments."""
    # Twice the reward is integer-valued: -6 invalid format, -2 missing assignment,
    # -1 wrong assignment, +6 correct. Recover the integer first and second sums.
    total = 2 * n * mean
    squares = 4 * ((n - 1) * sample_std**2 + n * mean**2)
    if n < 2 or sample_std < 0 or total != round(total) or abs(squares - round(squares)) >= 0.01:
        raise ValueError(f"Incompatible logged moments for batch of {n}: {mean}, {sample_std}")
    total, squares = round(total), round(squares)
    feasible = []
    for correct in range(n + 1):
        # Eliminate the wrong-answer count using the total number of completions.
        # The two sums then determine the invalid-format and missing-assignment counts.
        five_invalid_plus_missing = 7 * correct - n - total
        invalid, remainder = divmod(squares - n - 35 * correct - 3 * five_invalid_plus_missing, 20)
        missing = five_invalid_plus_missing - 5 * invalid
        wrong = n - invalid - missing - correct
        if remainder == 0 and min(invalid, missing, wrong) >= 0:
            feasible.append((correct, wrong, missing, invalid))
    if not feasible:
        raise ValueError(f"No feasible reward histogram for batch of {n}: {mean}, {sample_std}")
    return feasible


def compatible_assignments(n, mean, sample_std):
    """Return (fully correct, scorable) pairs in increasing order of correct count."""
    return [(c, c + w) for c, w, _, _ in compatible_histograms(n, mean, sample_std)]


def unanimous_bounds(counts, group_size, uniform):
    """Min and max groups entirely in the first category, given the number with one reward."""
    if group_size < 2 or not counts or min(counts) < 0 or sum(counts) % group_size:
        raise ValueError("Invalid reward group counts")
    groups = sum(counts) // group_size
    if not isinstance(uniform, int) or not 0 <= uniform <= groups:
        raise ValueError("Invalid reward group counts")
    # Each mixed group can contain at most group_size - 1 of any one category.
    # This is sufficient too. Deal the remaining rewards cyclically to the mixed
    # groups, one category at a time. Each group fills, and none can be uniform.
    capacity = (groups - uniform) * (group_size - 1)
    lower = [max(0, (n - capacity + group_size - 1) // group_size) for n in counts]
    upper = [n // group_size for n in counts]
    if any(a > b for a, b in zip(lower, upper, strict=True)) or not sum(lower) <= uniform <= sum(upper):
        return None
    return max(lower[0], uniform - sum(upper[1:])), min(upper[0], uniform - sum(lower[1:]))


def compatible_correct_counts(n, mean, sample_std):
    return [correct for correct, _ in compatible_assignments(n, mean, sample_std)]


def summarize(run, steps):
    return dict(run=run, first_update=steps[0][0], last_update=steps[-1][0],
                completions=sum(n for _, n, _ in steps),
                correct_min=sum(counts[0][0] for _, _, counts in steps),
                correct_max=sum(counts[-1][0] for _, _, counts in steps),
                exact_updates=sum(len(counts) == 1 for _, _, counts in steps),
                scorable_min=sum(min(p for _, p in counts) for _, _, counts in steps),
                scorable_max=sum(max(p for _, p in counts) for _, _, counts in steps))


def analyze(directory):
    runs = defaultdict(list)
    with (directory / "moments.tsv").open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            steps = runs[row["run"]]
            step, n = int(row["update"]), int(row["completions"])
            if step != len(steps) + 1:
                raise ValueError(f"Missing or repeated update in {row['run']} at {step}")
            counts = compatible_assignments(n, float(row["mean"]), float(row["sample_std"]))
            steps.append((step, n, counts))
    blocks = []
    for name, steps in runs.items():
        blocks.extend(summarize(name, steps[i:i + 100]) for i in range(0, len(steps), 100))
        if name == "8b-iam":
            blocks.append(summarize(name, steps[:10]))
            if len(steps) > 110:
                blocks.append(summarize(name, steps[100:110]))
    with (directory / "blocks.tsv").open("w", newline="") as f:
        writer = csv.DictWriter(f, blocks[0], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(blocks)
    return blocks


def plot_minimum_lead(directory, blocks):
    by_run = {(r["run"], r["first_update"], r["last_update"]): r for r in blocks}
    data = ["updates\tminimum_lead_pp"]
    for adam in (r for r in blocks if r["run"] == "4b-adamw"):
        start, end = adam["first_update"], adam["last_update"]
        iam = by_run["4b-iam", start, end]
        if adam["completions"] != iam["completions"]:
            raise ValueError("Unequal rollout budgets")
        gap = 100 * (adam["correct_min"] - iam["correct_max"]) / adam["completions"]
        data.append(f"{start}–{end}\t{gap}")
    subprocess.run(["kuva", "bar", "-", "--header", "--label-col", "updates", "--value-col",
                    "minimum_lead_pp", "--title", "Minimum AdamW lead in sampled training accuracy",
                    "--x-label", "GRPO updates", "--y-label", "Percentage points", "--y-min", "0",
                    "--y-max", "11", "--color", "#267791", "--width", "800", "--height", "400",
                    "-o", str(directory / "minimum-lead.svg")],
                   input="\n".join(data) + "\n", text=True, check=True)


def plot_8b_training(directory, blocks):
    data = ["Updates\tScorable assignment\tCorrect assignment"]
    for row in blocks:
        start, end = row["first_update"], row["last_update"]
        if row["run"] == "8b-iam" and end - start == 99:
            unit = 100 / row["completions"]
            data.append(f"{start}–{end}\t{row['scorable_min'] * unit}\t{row['correct_min'] * unit}")
    if len(data) == 1:
        return
    subprocess.run(["kuva", "bar", "-", "--header", "--label-col", "Updates",
                    "--y", "Scorable assignment,Correct assignment", "--palette", "wong",
                    "--title", "8B Input-Aware Muon on Knights and Knaves",
                    "--subtitle", "Lower bounds from 25,600 sampled training answers per block",
                    "--x-label", "GRPO updates", "--y-label", "Share of all completions (%)",
                    "--y-min", "0", "--y-max", "100", "--width", "900", "--height", "450",
                    "--na-strategy", "error", "-o", str(directory / "8b-training.svg")],
                   input="\n".join(data) + "\n", text=True, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory containing moments.tsv")
    parser.add_argument("--plot", action="store_true", help="Render the training figures with Kuva")
    args = parser.parse_args()
    blocks = analyze(args.directory)
    if args.plot:
        plot_minimum_lead(args.directory, blocks)
        plot_8b_training(args.directory, blocks)
