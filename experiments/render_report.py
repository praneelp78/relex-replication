"""Render all eight article tables and Kuva figures; optionally add matched evaluation grids."""

import argparse
import base64
import csv
import html
import json
import re
import subprocess
from pathlib import Path

SOURCE = "https://labs.baseten.co/articles/the-unreasonable-efficiency-of-a-single-gradient-step"
TITLES = [
    "MATH repairs in the Base Labs run",
    "MATH repairs in the released checkpoint",
    "MATH accuracy by observed training prefix",
    "First-step extrapolation across tasks",
    "RELEX accuracy by observed training prefix",
    "Rescaling the 4B extrapolation",
    "8B extrapolation across prediction horizons",
    "Rescaling the 8B extrapolation",
]
TASKS = {
    "Knights & Knaves": "4b-kk",
    "IFEval": "4b-ifeval",
    "Function calling": "4b-fc",
    "MATH 1.5B": "1.5b-math",
    "MATH 4B": "4b-math",
}


def specification(i, row, column, target):
    if i < 2:
        return "1.5b-math", "prefix-2" if i == 0 else "released"
    if i == 2:
        return "1.5b-math", ("raw-" if column.startswith("Raw") else "prefix-") + row[0]
    task = TASKS[column.split(" (")[0]]
    if i > 5:
        task = task.replace("4b-", "8b-")
    name = row[0]
    if name == "Base":
        return task, "base"
    if name.startswith(("Actual step", "Step ", "Trained ")):
        return task, "raw-" + name.split()[-1]
    if i == 3:
        return task, "best-alpha"
    if i == 4:
        return task, "prefix-" + name
    if i == 6:
        return task, ("horizon-" if row[1] == "RELEX-K" else "raw-") + target
    scale = name.removeprefix("λ = ")
    if scale == "1":
        return task, "prefix-75" if i == 5 else "horizon-500"
    return task, "scale-" + scale


def score(path, task):
    s = json.loads(path.read_text())
    if task.endswith("-fc"):
        s = s["callable"]
    return 100 * s["correct"] / s["questions"]


def read_value(folder, i, row, col, task, variant):
    root = folder / task
    if i < 2:
        path = root / variant / "repairs.json"
        if not path.exists():
            return None
        pairs = json.loads(path.read_text())
        key = {
            "Heavy repetition": "heavy_repetition",
            "Hit the output limit without heavy repetition": "cap_without_repetition",
            "Neither heavy repetition nor output limit": "neither",
        }[row[0]]
        n = pairs[key]["repairs"]
        return (
            str(n)
            if col == "Questions"
            else (f"{100 * n / pairs['total']['repairs']:.1f}%" if pairs["total"]["repairs"] else None)
        )
    if variant == "best-alpha":
        # The article's Table 4 selects from this exact test-set grid.
        grid = [(a, root / f"alpha-{a}" / "summary.json") for a in (1, 3, 10, 30, 100, 300, 500)]
        if any(not path.exists() for _, path in grid):
            return None
        val, alpha = max((score(path, task), -a) for a, path in grid)
        return f"{val:.2f} (λ={-alpha})"
    path = root / variant / "summary.json"
    return f"{score(path, task):.2f}" if path.exists() else None


def headline(results, output):
    # The article gives the 1000x experiment in its text, outside the eight tables.
    variants = [
        ("Base", "base", "46.86"),
        ("First update × 1,000", "alpha-1000", "66.66"),
        ("Two updates extrapolated to step 500", "prefix-2", "66.02"),
        ("Trained 500 updates", "raw-500", "63.80"),
    ]
    if results:
        variants.append(("First update with matched activation RMS", "activation-rms-matched", "—"))
    arms = {"shared": "Shared base", "adamw": "AdamW", "input-aware-muon": "Input-Aware Muon"}
    if results and any((results / "adamw-prefix-control").glob("*/*/summary.json")):
        arms["adamw-prefix-control"] = "AdamW two-update run"
    labels = ["Published", *arms.values()] if results else ["Published"]
    header = "".join(f"<th>{label}</th>" for label in ["Checkpoint", *labels])
    rows = []
    plot = []
    for label, variant, reference in variants:
        values = [reference]
        if results:
            for source in arms:
                path = results / source / "1.5b-math" / variant / "summary.json"
                distinct = (variant == "base") == (source == "shared")
                values.append(f"{score(path, '1.5b-math'):.2f}" if distinct and path.exists() else "—")
        rows.append("<tr>" + "".join(f"<td>{v}</td>" for v in [label, *values]) + "</tr>")
        for series, val in zip(labels, values, strict=True):
            if val != "—":
                plot.append([label.replace("Two updates extrapolated to step 500", "Two-step RELEX")
                             .replace("First update with matched activation RMS", "Matched activation RMS"),
                             series, val])
    chart = output / "math-headline.tsv"
    with chart.open("w") as file:
        writer = csv.writer(file, delimiter="\t")
        writer.writerow(["Checkpoint", "Source", "Accuracy"])
        writer.writerows(plot)
    figure = output / "math-headline.svg"
    subprocess.run(["kuva", "bar", str(chart), "--label-col", "Checkpoint", "--value-col", "Accuracy",
                    "--color-by", "Source", "--palette", "wong", "--width", "1250", "--height", "450",
                    "--title", "First-step extrapolation on Qwen2.5-Math-1.5B", "--y-label", "MATH accuracy (%)",
                    "--y-min", "0", "-o", str(figure)], check=True)
    svg = base64.b64encode(figure.read_bytes()).decode("ascii")
    return ("<section><h2>Single-step extrapolation on MATH</h2>"
            "<p>Greedy accuracy on 5,000 questions (%). Both Engram arms use the same base evaluation.</p>"
            f'<img alt="First-step MATH accuracy" src="data:image/svg+xml;base64,{svg}">'
            f"<table><thead><tr>{header}</tr></thead><tbody>{''.join(rows)}</tbody></table></section>")


def paired_table(paths):
    if not paths:
        return ""
    labels = ["Task", "Input-Aware setting", "AdamW setting", "Control run", "Items", "IAM only", "AdamW only",
              "IAM − AdamW (pp)", "95% paired interval (pp)", "IAM repetitive", "AdamW repetitive"]
    header = "".join(f"<th>{text}</th>" for text in labels)
    rows = []
    for path in paths:
        with path.open() as f:
            for r in csv.DictReader(f, delimiter="\t"):
                if r["base_cohort"] != "all":
                    continue
                interval = f'{float(r["paired_ci_low_pp"]):.2f} to {float(r["paired_ci_high_pp"]):.2f}'
                values = [r["task"], r["variant"], r["control_variant"], r["control_arm"], r["items"], r["iam_only"],
                          r["adamw_only"], f'{float(r["accuracy_difference_pp"]):+.2f}', interval,
                          r["iam_repetitive"], r["adamw_repetitive"]]
                rows.append("<tr>" + "".join(f"<td>{html.escape(v)}</td>" for v in values) + "</tr>")
    return ("<section><h2>Matched optimizer comparisons</h2>"
            "<p>The two win counts identify questions answered correctly by one optimizer. "
            "Intervals use the paired standard error across evaluation items for these training runs. "
            "Repetition counts cover all generated answers.</p>"
            f"<table><thead><tr>{header}</tr></thead><tbody>{''.join(rows)}</tbody></table></section>")


def failure_figure(results, paths, output):
    if not results or not paths:
        return ""
    task = "1.5b-math"
    source = results / "input-aware-muon" / task / "alpha-1000" / "repairs.json"
    if not source.exists():
        return ""
    cohorts = json.loads(source.read_text())
    data = {"Base": (cohorts["heavy_repetition"]["questions"], results / "shared" / task / "base")}
    chosen = {"alpha-1000": "Input-Aware Muon × 1,000", "activation-rms-matched": "Matched activation RMS"}
    controls = {"adamw": "AdamW × 1,000", "adamw-prefix-control": "Two-update AdamW × 1,000"}
    for path in paths:
        with path.open() as f:
            for r in csv.DictReader(f, delimiter="\t"):
                if r["task"] != task or r["variant"] not in chosen or r["base_cohort"] != "all":
                    continue
                if r["control_arm"] in controls:
                    directory = results / r["control_arm"] / task / "alpha-1000"
                    data[controls[r["control_arm"]]] = (int(r["adamw_repetitive"]), directory)
                data[chosen[r["variant"]]] = (int(r["iam_repetitive"]),
                                               results / "input-aware-muon" / task / r["variant"])
    table = output / "math-failure-rates.tsv"
    with table.open("w") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["Checkpoint", "Measure", "Percent"])
        for label in ["Base", *controls.values(), *chosen.values()]:
            if label in data:
                repeats, directory = data[label]
                summary = json.loads((directory / "summary.json").read_text())
                writer.writerow([label, "Heavy repetition", 100 * repeats / summary["questions"]])
                writer.writerow([label, "Reached output cap", round(100 * summary["cap_hit_rate"], 4)])
    figure = output / "math-failure-rates.svg"
    subprocess.run(["kuva", "bar", str(table), "--label-col", "Checkpoint", "--value-col", "Percent",
                    "--color-by", "Measure", "--palette", "wong", "--width", "1250", "--height", "450",
                    "--title", "Repetition and output-cap hits on MATH", "--y-label", "Share of 5,000 answers (%)",
                    "--y-min", "0", "-o", str(figure)], check=True)
    svg = base64.b64encode(figure.read_bytes()).decode("ascii")
    return ("<section><h2>Output failures after one extrapolated update</h2>"
            "<p>An answer may both repeat and reach the output cap.</p>"
            f'<img alt="MATH output failure rates" src="data:image/svg+xml;base64,{svg}"></section>')


def first_step_scales(results, output):
    if not results:
        return ""
    rows = []
    for arm, label in (("input-aware-muon", "Input-Aware Muon"), ("adamw", "AdamW")):
        for factor in (1, 3, 10, 30, 100, 300, 500, 1000, 3000):
            path = results / arm / "1.5b-math" / f"alpha-{factor}" / "summary.json"
            repairs = path.with_name("repairs.json")
            if not path.exists() or not repairs.exists():
                return ""
            summary = json.loads(path.read_text())
            cohorts = json.loads(repairs.read_text())
            if summary["questions"] != 5000 or cohorts["total"]["questions"] != 5000:
                raise ValueError(f"Incomplete MATH score at {path}")
            rows.append((factor, label, 100 * summary["correct"] / summary["questions"],
                         round(100 * summary["cap_hit_rate"], 2), cohorts["heavy_repetition"]["net"],
                         cohorts["cap_without_repetition"]["net"], cohorts["neither"]["net"]))
    data = output / "math-first-step-scales.tsv"
    with data.open("w") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(["Multiplier", "Optimizer", "Accuracy (%)", "Output cap (%)",
                         "Net correct: base repeated", "Net correct: base capped without repetition",
                         "Net correct: other base answers"])
        writer.writerows(rows)
    figure = output / "math-first-step-scales.svg"
    subprocess.run(["kuva", "line", str(data), "--x", "Multiplier", "--y", "Accuracy (%)",
                    "--color-by", "Optimizer", "--log-x", "--legend", "--palette", "wong",
                    "--width", "790", "--height", "370", "--x-label", "First update multiplier",
                    "--y-label", "MATH accuracy (%)", "--title", "Extrapolating the first saved GRPO update",
                    "--subtitle", "Nine positive multipliers  |  Same 5,000 questions for both optimizers",
                    "-o", str(figure)], check=True)
    svg = base64.b64encode(figure.read_bytes()).decode("ascii")
    return ('<section><h2>First-update multiplier sweep</h2>'
            f'<img alt="MATH accuracy by first-update multiplier" src="data:image/svg+xml;base64,{svg}"></section>')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, help="parent of adamw and input-aware-muon folders")
    p.add_argument("--paired", nargs="+", type=Path, help="paired TSV files from experiments.paired_results")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    tables = json.loads(Path(__file__).with_name("article_tables.json").read_text())
    labels_by_source = {"Published": "Published", "adamw": "AdamW", "input-aware-muon": "Input-Aware Muon",
                        "adamw-prefix-control": "AdamW two-update run", "shared": "Engram released checkpoint"}
    sections = [headline(args.results, args.output), first_step_scales(args.results, args.output),
                failure_figure(args.results, args.paired, args.output),
                paired_table(args.paired)]
    for i, table in enumerate(tables):
        sources = ["Published"]
        if args.results:
            arms = ["shared"] if i == 1 else ["adamw", "input-aware-muon"]
            if i in (0, 2, 4):
                arms.append("adamw-prefix-control")
            sources.extend(arm for arm in arms if (args.results / arm).is_dir())
        headers, *rows = table
        labels = 2 if i == 6 else 1
        cells = []
        tab = [
            "<table><thead><tr>"
            + "".join(f"<th>{html.escape(h)}</th>" for h in ["Source", *headers])
            + "</tr></thead><tbody>"
        ]
        for row in rows:
            if row[0]:
                target = row[0]
            for source in sources:
                values = []
                for col, old in zip(headers[labels:], row[labels:], strict=True):
                    task, variant = specification(i, row, col, target)
                    value = (
                        old if source == "Published" else read_value(args.results / source, i, row, col, task, variant)
                    )
                    values.append(value)
                    if value is None or (i < 2 and col == "Questions"):
                        continue
                    condition = target if i == 6 else row[0]
                    if i < 2:
                        condition = {
                            "Heavy repetition": "Repetition",
                            "Hit the output limit without heavy repetition": "Output cap",
                            "Neither heavy repetition nor output limit": "Neither",
                        }[condition]
                    condition = condition.replace("Single-step extrapolation", "Best first step")
                    series = col.split(" (")[0] if i >= 2 else "Share of repairs"
                    if i == 6:
                        series += " / " + row[1]
                    if len(sources) > 1:
                        series += " / " + labels_by_source[source]
                    cells.append([condition, series, float(re.match(r"[0-9.]+", value)[0])])
                tab.append(
                    "<tr>"
                    + "".join(f"<td>{html.escape(v) if v is not None else '—'}</td>"
                              for v in [labels_by_source[source], *row[:labels], *values])
                    + "</tr>"
                )
        tab.append("</tbody></table>")
        name = f"table-{i + 1}"
        path = args.output / f"{name}.tsv"
        with path.open("w") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(["Condition", "Series", "Percent"])
            w.writerows(cells)
        fig = args.output / f"{name}.svg"
        subprocess.run(
            [
                "kuva",
                "bar",
                str(path),
                "--label-col",
                "Condition",
                "--value-col",
                "Percent",
                "--color-by",
                "Series",
                "--palette",
                "wong",
                "--title",
                TITLES[i],
                "--subtitle",
                "Base Labs published values" if len(sources) == 1 else "Published values and completed evaluations",
                "--y-label",
                "Share of repairs (%)" if i < 2 else "Accuracy (%)",
                "--width",
                "1250",
                "--height",
                "470",
                "--y-min",
                "0",
                "-o",
                str(fig),
            ],
            check=True,
        )
        svg = base64.b64encode(fig.read_bytes()).decode("ascii")
        sections.append(f'<section><h2>Table {i + 1}. {TITLES[i]}</h2>'
                        f'<img alt="{TITLES[i]}" src="data:image/svg+xml;base64,{svg}">{"".join(tab)}</section>')
    intro = (
        "Figures redraw the eight published tables. Each table retains its own reported values, including "
        "differences across tables. Table 4 selects the best multiplier on the test set. "
        "The Engram comparison in Table 1 uses the two-update fit extrapolated to step 500. "
        "The released checkpoint in Table 2 is shared across optimizers. "
        "Paired repair counts describe previously incorrect responses that became correct. "
        "Regressions are available in the measured repair files when evaluations are complete."
    )
    style = """
    body{max-width:1200px;margin:40px auto;font:16px system-ui;padding:0 20px;color:#202630}
    img{max-width:100%;height:auto}section{padding:20px 0;border-top:1px solid #ccc}
    table{border-collapse:collapse}td,th{padding:6px 12px;text-align:right;border-bottom:1px solid #ddd}
    td:first-child,th:first-child{text-align:left}
    """
    page = (f'<!doctype html><html lang="en"><meta charset="utf-8"><title>Base Labs extrapolation benchmarks</title>'
            f'<style>{style}</style><h1>Base Labs extrapolation benchmarks</h1><p>{intro} '
            f'<a href="{SOURCE}">Base Labs article</a>.</p>{"".join(sections)}</html>')
    (args.output / "report.html").write_text(page)


if __name__ == "__main__":
    main()
