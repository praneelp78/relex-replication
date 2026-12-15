"""Compare the same step-32 policy differences in weight space and on fixed late inputs."""

import argparse
import json
import math
from pathlib import Path

import torch

from experiments.early_response_path import fixed_inputs
from experiments.iam_extension.compare import weight_digest
from experiments.iam_extension.repair import ARMS, STEPS, verify_history
from experiments.iam_extension.repair_readout import BASE_WEIGHTS, PLAN
from experiments.knights_knaves_outcomes import write_table
from experiments.replay_early_updates import read
from relex_replication.data import sha256_file
from relex_replication.extrapolate import TensorStore

SEED_MANIFEST = "ee1b59550a8d1fae8fc3e929f2bf4402a8d0812603fcd3d8d89a85b97f3edf08"


def products(a, b):
    return [a.numel(), *(float((x * y).sum(dtype=torch.float64)) for x, y in ((a, a), (b, b), (a, b)))]


def summarize(rows):
    n, aa, bb, ab = map(sum, zip(*rows, strict=True))
    return dict(
        coordinates=n,
        arm_rms=math.sqrt(aa / n),
        adamw_rms=math.sqrt(bb / n),
        arm_over_adamw=math.sqrt(aa / bb) if bb else None,
        cosine=ab / math.sqrt(aa * bb) if aa and bb else None,
    )


def layer_products(arm, adamw, inputs):
    if arm.shape != adamw.shape or inputs.size(1) % 2:
        raise ValueError("Mismatched policy shapes or odd probe count")
    result = dict(weights=products(arm, adamw))
    x, y = arm @ inputs, adamw @ inputs
    for i, (a, b) in enumerate(zip(x.chunk(2, dim=1), y.chunk(2, dim=1), strict=True), 1):
        result[f"responses_{i}"] = products(a, b)
    return result


def verified_policy(root, name, plan):
    folder = root / name / "resume" / f"checkpoint-{STEPS}"
    state = json.loads((root / name / "metrics.json").read_text())
    verify_history(state, plan)
    model = json.loads((root / "dev" / name / "evaluation.json").read_text())["model"]
    digest = sha256_file(folder / "model.safetensors")
    if digest != weight_digest(model["files"]) or folder.resolve() != Path(model["path"]).resolve():
        raise ValueError(f"Wrong evaluated checkpoint for {name}")
    return TensorStore(folder), digest, state["log_history"][-1]["net_rms"]


def measure(root, seed, arm, out):
    if sha256_file(root / "plan.json") != PLAN or sha256_file(seed / "SHA256SUMS") != SEED_MANIFEST:
        raise ValueError("Unexpected experiment plan or metric source")
    plan = json.loads((root / "plan.json").read_text())
    base = TensorStore(seed / "base_model")
    if weight_digest({p.name: sha256_file(p) for p in set(base.files.values())}) != BASE_WEIGHTS:
        raise ValueError("Unexpected base weights")
    left, left_hash, left_sample = verified_policy(root, arm, plan)
    right, right_hash, right_sample = verified_policy(root, "adamw", plan)
    if not left.names == right.names == base.names:
        raise ValueError("Different models")
    step, inputs = fixed_inputs(base, seed / "resume/checkpoint-500", probes=128, seed=1)
    if step != 497 or len(inputs) != 252:
        raise ValueError("Wrong fixed metric")
    print(f"Checked both policies and {len(inputs)} input factors", flush=True)
    layers = []
    for name, probes in inputs.items():
        w = read(base, name).float()
        x = read(left, name).float().sub_(w)
        y = read(right, name).float().sub_(w)
        metrics = layer_products(x, y, probes)
        if any(f".layers.{i}." in name for i in (0, 17, 35)):
            metrics["sample"] = products(x[::64], y[::64])
        for space, (n, aa, bb, ab) in metrics.items():
            layers.append(dict(weight=name, space=space, n=n, aa=aa, bb=bb, ab=ab))
    rows = []
    for space in ("sample", "weights", "responses_1", "responses_2", "responses"):
        parts = ["responses_1", "responses_2"] if space == "responses" else [space]
        subset = [(r["n"], r["aa"], r["bb"], r["ab"]) for r in layers if r["space"] in parts]
        summary = summarize(subset)
        if space == "sample" and (
            len(subset) != 21
            or not math.isclose(summary["arm_rms"], left_sample, rel_tol=1e-4)
            or not math.isclose(summary["adamw_rms"], right_sample, rel_tol=1e-4)
        ):
            raise ValueError("Recomputed sample differs from the training probe")
        rows.append(dict(arm=arm, space=space, **summary, arm_sha256=left_hash, adamw_sha256=right_hash))
        print(space, summary, flush=True)
    out.mkdir(parents=True, exist_ok=False)
    write_table(out / "layers.tsv", layers)
    write_table(out / "geometry.tsv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=Path)
    parser.add_argument("arm", choices=sorted(set(ARMS) - {"adamw"}))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    measure(args.root, args.seed, args.arm, args.output)
