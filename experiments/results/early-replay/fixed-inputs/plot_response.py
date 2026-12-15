"""Build the step magnitude and alignment figures from summarize_response_path output."""

import argparse
import csv
import subprocess
from pathlib import Path


def plot(root, extension):
    with (root / "response-55.tsv").open() as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t") if r["half"] == "0" and r["start"] == "0"]
    if [int(r["step"]) for r in rows] != list(range(1, 56)):
        raise ValueError("Incomplete paired path")
    for name, metric, first, title, ylabel, bounds in [
        (
            "sizes",
            "update_rms",
            1,
            "IAM catches up in single-step magnitude",
            "RMS response × 1,000,000",
            ["--log-y", "--y-min", "8", "--y-max", "1000"],
        ),
        (
            "alignment",
            "gap_cosine",
            3,
            "IAM partly reverses earlier movement while AdamW reinforces it",
            "Cosine with movement through t − 2",
            ["--y-min=-0.25", "--y-max", "1"],
        ),
    ]:
        table = root / f"{name}-55.tsv"
        with table.open("w", newline="") as f:
            writer = csv.writer(f, delimiter="\t", lineterminator="\n")
            writer.writerow(["optimizer", "update", "value"])
            for arm in ["IAM", "AdamW"]:
                for row in rows[first - 1 :]:
                    value = float(row[f"{arm.lower()}_{metric}"])
                    writer.writerow([arm, row["step"], value * 1e6 if name == "sizes" else value])
        subprocess.run(
            [
                "kuva",
                "line",
                str(table),
                "--header",
                "--x",
                "update",
                "--y",
                "value",
                "--color-by",
                "optimizer",
                "--stroke-width",
                "2.6",
                "--legend",
                "--width",
                "880",
                "--height",
                "410",
                "--palette",
                "wong",
                "--x-min",
                "0",
                "--x-max",
                "56",
                "--x-label",
                "GRPO update (t)",
                "--y-label",
                ylabel,
                "--title",
                title,
                "--na-strategy",
                "error",
                *bounds,
                "-o",
                str(root / f"{name}-55.{extension}"),
            ],
            check=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extension", choices=["svg", "png"], default="svg")
    plot(Path(__file__).parent, parser.parse_args().extension)
