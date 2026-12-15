"""Train one screen arm and track the visible BF16 policy on fixed rows."""

import json
import math
import sys
from pathlib import Path

import torch
from transformers import TrainerCallback

from experiments.iam_extension.repair import ARMS, PROMPTS, SAMPLES
from experiments.iam_extension.sweep import write_json
from relex_replication import train


def sample(model, gradients=False):
    # Fix the probes before optimization. Sample 1/64 of the output coordinates
    # of every hidden linear layer in three blocks, preserving every input column.
    parts = []
    for name, p in model.named_parameters():
        if any(f".layers.{i}." in name for i in (0, 17, 35)) and name.endswith("_proj.weight"):
            x = p.grad if gradients else p
            parts.append(x.detach()[::64].contiguous().cpu().float().flatten())
    if len(parts) != 21:
        raise ValueError(f"Expected 21 Qwen projection matrices, found {len(parts)}")
    return torch.cat(parts)


def cosine(x, y):
    denom = x.norm() * y.norm()
    return (x @ y / denom).item() if denom > 0 else None


class Probe(TrainerCallback):
    def __init__(self, directory, expected, *, prompts=PROMPTS, ranks=2):
        self.directory = directory
        self.expected = expected
        self.samples = prompts * SAMPLES
        self.ranks = ranks
        self.total = 0
        self.history = []

    def on_train_begin(self, args, state, control, model, **kwargs):
        if args.world_size != self.ranks or args.gradient_accumulation_steps * self.ranks != self.samples:
            raise ValueError("Unexpected rollout or accumulation size")
        if state.is_world_process_zero:
            self.origin = self.prior = self.current = sample(model)

    def on_pre_optimizer_step(self, args, state, control, model, **kwargs):
        if state.is_world_process_zero:
            self.gradient = sample(model, True)

    def on_step_end(self, args, state, control, model, **kwargs):
        if state.is_world_process_zero:
            after = sample(model)
            delta = after - self.current
            net = after - self.origin
            self.metrics = dict(
                rms=delta.square().mean().sqrt().item(),
                net_rms=net.square().mean().sqrt().item(),
                changed=(delta != 0).float().mean().item(),
                descent_cos=cosine(delta, -self.gradient),
                prior_cos=cosine(delta, self.prior - self.origin),
            )
            self.prior, self.current = self.current, after

    def on_log(self, args, state, control, logs, **kwargs):
        if "reward" not in logs:
            return
        row = {
            k: float(logs[k])
            for k in (
                "loss",
                "reward",
                "reward_std",
                "grad_norm",
                "learning_rate",
                "num_tokens",
                "completions/mean_length",
                "completions/clipped_ratio",
                "frac_reward_zero_std",
                "entropy",
            )
        }
        prompts = row["num_tokens"] - self.total - self.samples * row["completions/mean_length"]
        if prompts != self.expected[state.global_step - 1] or not all(math.isfinite(x) for x in row.values()):
            raise ValueError(f"Training quality check failed at {state.global_step}, prompt tokens {prompts}")
        self.total = row["num_tokens"]
        if state.is_world_process_zero:
            row.update(step=state.global_step, **self.metrics)
            self.history.append(row)
            write_json(self.directory / "metrics.json", dict(global_step=state.global_step, log_history=self.history))


def main(root, name):
    args = [
        "--config",
        str(root / f"{name}.json"),
        "--env",
        "kk",
        "--output",
        str(root / name),
        "--gradient-checkpointing",
        "--disable-vllm-custom-all-reduce",
    ]
    if name == "adamw":
        args += ["--optimizer", "adamw", "--adamw-cpu-state"]
    else:
        scale, momentum = ARMS[name]
        args += [
            "--optimizer",
            "input-aware-muon",
            "--iam-share-metrics",
            "--iam-cpu-state",
            "--iam-hidden-lr-scale",
            str(scale),
            "--iam-momentum",
            str(momentum),
        ]
    expected = json.loads((root / "plan.json").read_text())["prompt_tokens"]
    train.main(args, callbacks=[Probe(root / name, expected)], local_base=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
