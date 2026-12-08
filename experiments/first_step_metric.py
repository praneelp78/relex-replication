"""Measure BF16 checkpoint displacements in a retained IAM input metric of matched GRPO runs."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM

from relex_replication.extrapolate import TensorStore


def cosine(product, left_energy, right_energy):
    norm = (left_energy * right_energy).sqrt().item()
    return product.item() / norm if norm else None


def measure(iam, adamw, probes, iam_weights=None, adamw_weights=None, start_step=0,
            metric_checkpoint=None, seed=1, identity=False):
    checkpoint = metric_checkpoint or (iam / "resume/checkpoint-10")
    saved = torch.load(checkpoint / "optimizer.pt", mmap=True, map_location="cpu", weights_only=True)
    groups = [g for g in saved["param_groups"] if g["iam"]]
    if len(groups) != 1:
        raise ValueError("expected a single hidden-matrix parameter group")
    step, refresh = groups[0]["step_index"], groups[0]["refresh"]
    if step < 1 or refresh < 1 or checkpoint.name != f"checkpoint-{step}":
        raise ValueError("checkpoint directory and serialized optimizer state disagree")
    collected = 1 + ((step - 1) // refresh) * refresh
    if metric_checkpoint is None and collected != 1:
        raise ValueError("expected the initial input metric in the step-10 checkpoint")
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(iam / "base_model", local_files_only=True))
    hidden = [name + ".weight" for name, module in model.named_modules()
              if isinstance(module, torch.nn.Linear) and module is not model.get_output_embeddings()]
    base = TensorStore(iam / "base_model")
    muon = TensorStore(iam_weights or iam / "trajectory/global_step_1")
    adam = TensorStore(adamw_weights or adamw / "trajectory/global_step_1")
    iam_start = TensorStore(iam / f"trajectory/global_step_{start_step}") if start_step else base
    adamw_start = TensorStore(adamw / f"trajectory/global_step_{start_step}") if start_step else base
    if any(base.names != store.names for store in (muon, adam, iam_start, adamw_start)):
        raise ValueError("inconsistent tensors in the matched checkpoints")
    rng = torch.Generator().manual_seed(seed)
    energy = torch.zeros((2, probes), dtype=torch.float64)
    products = torch.zeros(probes, dtype=torch.float64)
    prior_energy = torch.zeros(2, dtype=torch.float64)
    prior_products = torch.zeros(2, dtype=torch.float64)
    rows = []
    output_dims = 0
    for name, pid in zip(hidden, groups[0]["params"], strict=True):
        state = saved["state"][pid]
        m, n = base.shape(name)
        if state["factor"].shape != (n, n) or state["master"].shape != (m, n):
            raise ValueError(f"optimizer parameter mapping disagrees at {name}")
        # E||D L z||^2 = ||D L||_F^2. The same probes enter both optimizer arms.
        white = torch.randn(n, probes, generator=rng)
        inputs = white if identity else state["factor"] @ white
        iam_before = iam_start.read_block(name, 0, m).float()
        adamw_before = adamw_start.read_block(name, 0, m).float() if start_step else iam_before
        responses = [arm.read_block(name, 0, m).float().sub_(before) @ inputs
                     for arm, before in ((muon, iam_before), (adam, adamw_before))]
        power = torch.stack([x.square().sum(0).double() for x in responses])
        energy += power
        products += (responses[0] * responses[1]).sum(0).double()
        output_dims += m
        row = {"weight": name, "iam_output_rms": (power[0].mean() / m).sqrt().item(),
               "adamw_output_rms": (power[1].mean() / m).sqrt().item()}
        if start_step:
            original = base.read_block(name, 0, m).float()
            for i, (tag, before) in enumerate((("iam", iam_before), ("adamw", adamw_before))):
                prior = (before - original) @ inputs
                squared = prior.square().sum(0).double().mean()
                product = (prior * responses[i]).sum(0).double().mean()
                prior_energy[i] += squared
                prior_products[i] += product
                row[f"{tag}_prior_cosine"] = cosine(product, squared, power[i].mean())
        rows.append(row)
    avg = energy.mean(1)
    result = {"probes_per_matrix": probes, "seed": seed, "matrices": len(rows),
              "iam_output_rms": (avg[0] / output_dims).sqrt().item(),
              "adamw_output_rms": (avg[1] / output_dims).sqrt().item(),
              "adamw_to_iam_rms_ratio": (avg[1] / avg[0]).sqrt().item() if avg[0].item() else None,
              "metric_cosine": cosine(products.mean(), avg[0], avg[1]), "layers": rows}
    if identity:
        result["metric"] = "identity"
    elif metric_checkpoint is not None:
        result.update(metric_checkpoint_step=step, metric_collection_step=collected)
    if start_step:
        result["start_step"] = start_step
        for i, tag in enumerate(("iam", "adamw")):
            result[f"{tag}_prior_cosine"] = cosine(prior_products[i], prior_energy[i], avg[i])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--iam", type=Path, required=True)
    p.add_argument("--adamw", type=Path, required=True)
    p.add_argument("--probes", type=int, default=32)
    p.add_argument("--iam-weights", type=Path, help="final IAM checkpoint or materialized extrapolation")
    p.add_argument("--adamw-weights", type=Path, help="final AdamW checkpoint or materialized extrapolation")
    p.add_argument("--start-step", type=int, default=0, help="subtract each optimizer's checkpoint at this update (0 uses the shared base)")
    p.add_argument("--metric-checkpoint", type=Path, help="native IAM checkpoint containing the activation factors (default: initial metric)")
    p.add_argument("--seed", type=int, default=1, help="Gaussian probe seed, shared across optimizers")
    p.add_argument("--identity", action="store_true", help="use isotropic probes to measure weight-space alignment")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.probes < 1:
        p.error("probes must be positive")
    if args.start_step < 0:
        p.error("start step must be nonnegative")
    result = measure(args.iam, args.adamw, args.probes, args.iam_weights, args.adamw_weights,
                     args.start_step, metric_checkpoint=args.metric_checkpoint, seed=args.seed, identity=args.identity)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print({k: v for k, v in result.items() if k != "layers"})


if __name__ == "__main__":
    main()
