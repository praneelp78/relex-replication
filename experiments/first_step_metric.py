"""Measure the BF16 first update in the input metric shared by matched GRPO runs."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM

from relex_replication.extrapolate import TensorStore


def measure(iam, adamw, probes, iam_weights=None, adamw_weights=None):
    saved = torch.load(iam / "resume/checkpoint-10/optimizer.pt", mmap=True, map_location="cpu", weights_only=True)
    groups = [g for g in saved["param_groups"] if g["iam"]]
    if len(groups) != 1 or groups[0]["refresh"] < 10 or groups[0]["step_index"] != 10:
        raise ValueError("expected the initial input metric in the step-10 checkpoint")
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(iam / "base_model", local_files_only=True))
    hidden = [name + ".weight" for name, module in model.named_modules()
              if isinstance(module, torch.nn.Linear) and module is not model.get_output_embeddings()]
    base = TensorStore(iam / "base_model")
    muon = TensorStore(iam_weights or iam / "trajectory/global_step_1")
    adam = TensorStore(adamw_weights or adamw / "trajectory/global_step_1")
    if base.names != muon.names or base.names != adam.names:
        raise ValueError("inconsistent tensors in the matched checkpoints")
    rng = torch.Generator().manual_seed(1)
    energy = torch.zeros((2, probes), dtype=torch.float64)
    products = torch.zeros(probes, dtype=torch.float64)
    rows = []
    output_dims = 0
    for name, pid in zip(hidden, groups[0]["params"], strict=True):
        state = saved["state"][pid]
        m, n = base.shape(name)
        if state["factor"].shape != (n, n) or state["master"].shape != (m, n):
            raise ValueError(f"optimizer parameter mapping disagrees at {name}")
        # E||D L z||^2 = ||D L||_F^2. The same probes enter both optimizer arms.
        inputs = state["factor"] @ torch.randn(n, probes, generator=rng)
        weight = base.read_block(name, 0, m).float()
        responses = [(arm.read_block(name, 0, m).float().sub_(weight) @ inputs) for arm in [muon, adam]]
        power = torch.stack([x.square().sum(0).double() for x in responses])
        energy += power
        products += (responses[0] * responses[1]).sum(0).double()
        output_dims += m
        rows.append({"weight": name, "iam_output_rms": (power[0].mean() / m).sqrt().item(),
                     "adamw_output_rms": (power[1].mean() / m).sqrt().item()})
    avg = energy.mean(1)
    return {"probes_per_matrix": probes, "seed": 1, "matrices": len(rows),
            "iam_output_rms": (avg[0] / output_dims).sqrt().item(),
            "adamw_output_rms": (avg[1] / output_dims).sqrt().item(),
            "adamw_to_iam_rms_ratio": (avg[1] / avg[0]).sqrt().item(),
            "metric_cosine": (products.mean() / avg.prod().sqrt()).item(), "layers": rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--iam", type=Path, required=True)
    p.add_argument("--adamw", type=Path, required=True)
    p.add_argument("--probes", type=int, default=32)
    p.add_argument("--iam-weights", type=Path, help="measure a materialized IAM extrapolation")
    p.add_argument("--adamw-weights", type=Path, help="measure a materialized AdamW extrapolation")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.probes < 1:
        p.error("probes must be positive")
    result = measure(args.iam, args.adamw, args.probes, args.iam_weights, args.adamw_weights)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print({k: v for k, v in result.items() if k != "layers"})


if __name__ == "__main__":
    main()
