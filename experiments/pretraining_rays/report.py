"""Reproduce the initial pretraining-pilot tables and charts from the recorded H100 runs."""
import argparse
import csv
import json
import math
import subprocess
from pathlib import Path
from statistics import mean, median

from experiments.pretraining_rays.followup import EXTENDED, verify_replay
from experiments.pretraining_rays.select import paired_losses, read_pilots, select


def table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def report(source, output):
    runs = read_pilots(source)
    chosen = {arm: select(run) for arm, run in runs.items()}
    if chosen != json.loads((source / "selection.json").read_text()):
        raise ValueError("Selected radii differ from the H100 readout")
    output.mkdir(parents=True, exist_ok=True)
    curves, drift = [], []
    for arm, run in runs.items():
        for measurement in run["probes"]:
            step = measurement["step"]
            ordinary = next(r for r in measurement["curve"] if r["kind"] == "ordinary")
            for point in measurement["curve"]:
                if not math.isclose(point["realized_radius"], point["target_radius"], rel_tol=0.01, abs_tol=1e-9):
                    raise ValueError(f"Unmatched radius for {arm} at step {step}")
                curves.append(dict(arm=arm, step=step, split="check" if step in chosen[arm]["check_steps"] else "selection",
                                   kind=point["kind"], target_radius=point["target_radius"],
                                   realized_radius=point["realized_radius"], hidden_multiplier=point["multiplier"],
                                   unchanged_loss=mean(measurement["unchanged_losses"]), loss=mean(point["losses"]),
                                   loss_minus_ordinary=mean(x-y for x,y in zip(point["losses"],ordinary["losses"],strict=True))))
            if arm == "input-aware-muon":
                current, saved = measurement["layer_radii"], measurement["optimizer_metric_radii"]
                ratios = [x/y for x,y in zip(current, saved, strict=True)]
                drift.append(dict(step=step, updates_since_refresh=(step-1)%16, current_radius=max(current),
                                  stored_radius=max(saved), model_radius_ratio=max(current)/max(saved),
                                  median_layer_ratio=median(ratios), largest_current_layer=run["hidden_names"][current.index(max(current))]))
    table(output/"fresh-batch-loss.tsv", curves)
    table(output/"iam-radius.tsv", drift)
    labels = {"adamw": "AdamW", "muon": "Muon", "input-aware-muon": "Input-Aware Muon"}
    checks = [dict(step=s, **{labels[a]:v["check_loss_deltas"][i] for a,v in chosen.items()})
              for i,s in enumerate(chosen["muon"]["check_steps"])]
    table(output/"selected-checks.tsv", checks)
    style = ["--width","790","--height","370","--palette","wong","--x-label","Training update"]
    subprocess.run(["kuva","bar",str(output/"iam-radius.tsv"),"--label-col","step","--value-col","model_radius_ratio",
                    "--title","How far did the ordinary IAM update move on current inputs?",
                    "--subtitle","Current radius divided by cached radius  |  Metric refreshed at sampled updates 1, 33 and 241",
                    "--y-label","Current / cached radius",*style,"-o",str(output/"iam-radius.svg")],check=True)
    subprocess.run(["kuva","bar",str(output/"selected-checks.tsv"),"--label-col","step","--y",",".join(labels.values()),
                    "--title","Fresh-batch loss after rescaling one hidden-weight update",
                    "--subtitle","Development-selected radius minus ordinary update  |  Lower values favor rescaling",
                    "--y-label","Loss difference (nats/token)",*style,"-o",str(output/"selected-checks.svg")],check=True)


def report_extension(pilot, extension, output):
    original = json.loads((pilot / "muon.json").read_text())
    replay = json.loads((extension / "muon-extended.json").read_text())
    decision = select(replay, EXTENDED)
    decision["max_original_loss_discrepancy"] = verify_replay(original, replay)
    if decision != json.loads((extension / "extended-selection.json").read_text()):
        raise ValueError("Extended selection differs from the H100 readout")
    radii = [select(original)["radius"], decision["radius"]]
    labels = [f"Radius {radius:g}" for radius in radii]
    checks = []
    for measurement in replay["probes"]:
        if measurement["step"] in decision["check_steps"]:
            losses = paired_losses(measurement, EXTENDED)
            checks.append({"step": measurement["step"], **dict(zip(labels, (losses[r] for r in radii), strict=True))})
    data = output / "muon-extended-checks.tsv"
    table(data, checks)
    subprocess.run(["kuva", "bar", str(data), "--label-col", "step", "--y", ",".join(labels),
                    "--title", "A larger Muon step helped early and raised loss later",
                    "--subtitle", "Change from the ordinary update on four fresh text batches per checkpoint",
                    "--x-label", "Training update", "--y-label", "Loss difference (nats/token)",
                    "--width", "790", "--height", "370", "--palette", "wong",
                    "-o", str(output / "muon-extended-checks.svg")], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--extension", type=Path)
    args = parser.parse_args()
    report(args.source, args.output)
    if args.extension:
        report_extension(args.source, args.extension, args.output)
