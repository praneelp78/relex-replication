"""Time a matched single-rank GRPO refresh and check the resulting policy bytes."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import torch
from transformers import TrainerCallback

from experiments.iam_extension.clock import mfu, peak_tflops
from experiments.iam_extension.gram_profile import PhaseProfile
from experiments.iam_extension.gram_trace import GramTrace
from experiments.iam_extension.pair_replay import replay
from experiments.iam_extension.run import branch_recipe
from experiments.iam_extension.sweep import write_json
from relex_replication import train


class Clock(TrainerCallback):
    def __init__(self, dest, batch, profile=None):
        self.dest = dest
        self.batch = batch
        self.profile = profile
        self.count = 0
        self.history = []

    def on_train_begin(self, args, state, control, model, **kwargs):
        if args.world_size != 1 or args.gradient_accumulation_steps * args.per_device_train_batch_size != self.batch:
            raise ValueError("Unexpected rollout batch size")
        self.params = sum(p.numel() for p in model.parameters()) - model.get_input_embeddings().weight.numel()
        self.peak = peak_tflops(torch.cuda.get_device_name())

    def on_step_begin(self, args, state, control, **kwargs):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        self.begin = time.monotonic()
        if self.profile:
            self.profile.start(self.begin)

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        torch.cuda.synchronize()
        self.optim = time.monotonic()
        if self.profile:
            self.profile.before_optimizer(self.optim)

    def on_step_end(self, args, state, control, **kwargs):
        torch.cuda.synchronize()
        end = time.monotonic()
        self.row = dict(
            step=state.global_step,
            seconds=end - self.begin,
            optimizer_seconds=end - self.optim,
            reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
            allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        )
        if self.profile:
            self.row["profile"] = self.profile.finish(end, args.gradient_accumulation_steps)

    def on_log(self, args, state, control, logs, **kwargs):
        if "reward" not in logs:
            return
        tokens = logs["num_tokens"] - self.count
        self.count = logs["num_tokens"]
        generated = self.batch * logs["completions/mean_length"]
        if not 0 < generated < tokens:
            raise ValueError("Unexpected rollout lengths")
        if self.profile:
            pad = self.row["profile"]["padding"]
            if pad["completion_tokens"] != generated or pad["prompt_tokens"] != tokens - generated:
                raise ValueError("Loss masks disagree with logged lengths")
        for k in ("loss", "reward", "grad_norm", "reward_std"):
            if not math.isfinite(logs[k]):
                raise ValueError(f"Nonfinite {k}")
            self.row[k] = logs[k]
        self.row.update(
            tokens=tokens,
            generated=generated,
            tokens_per_s=tokens / self.row["seconds"],
            mfu=mfu(tokens, self.params, self.row["seconds"], 1, self.peak),
        )
        self.history.append(self.row)
        write_json(self.dest / "measurements.json", self.history)
        print("Timed update", self.row, flush=True)

    def on_train_end(self, args, state, control, model, **kwargs):
        digest = hashlib.sha256()
        for p in model.parameters():
            digest.update(p.detach().cpu().contiguous().view(torch.uint8).numpy())
        write_json(self.dest / "final.json", dict(steps=len(self.history), policy_sha256=digest.hexdigest()))


def main(root, base, chunk, batch, steps, *, trace=False, profile=False, pair_replay=False):
    if sum((trace, profile, pair_replay)) > 1:
        raise ValueError("Select one diagnostic at a time")
    dest = root / f"chunk-{chunk}"
    dest.mkdir()
    (dest / "base_model").symlink_to(base, target_is_directory=True)
    cfg = branch_recipe("4b", True, 8192, 2048, 2)
    cfg["model"].update(id=str(base), revision=None)
    training = cfg["training"]
    training.update(snapshot_steps="0", completions_per_update=batch, world_size=1)
    training["grpo"].update(
        generation_batch_size=batch, vllm_tensor_parallel_size=1, max_steps=steps, save_strategy="no"
    )
    if chunk > 1:
        training["input_aware_muon"]["gram_chunk"] = chunk
    write_json(dest / "run.json", dict(config=cfg, env="kk", world_size=1))
    recipe = root / f"recipe-{chunk}.json"
    write_json(recipe, dict(envs=dict(kk=cfg)))
    args = [
        "--env",
        "kk",
        "--config",
        str(recipe),
        "--output",
        str(dest),
        "--optimizer",
        "input-aware-muon",
        "--iam-cpu-state",
        "--iam-share-metrics",
        "--iam-gpu-gram-mb",
        "8192",
        "--iam-gpu-master-mb",
        "2048",
        "--iam-gram-chunk",
        str(chunk),
        "--disable-vllm-custom-all-reduce",
    ]
    phases = PhaseProfile() if profile else None
    callbacks = [Clock(dest, batch, phases)]
    probe = phases
    if trace:
        probe = GramTrace(dest)
        callbacks.append(probe)
        print("Tracing GRPO updates. Exclude measurement times from speed comparisons.", flush=True)
    trainer = train.main(
        args, callbacks=callbacks, local_base=True, observe_loss_inputs=probe.observe if probe else None
    )
    if json.loads((dest / "final.json").read_text())["steps"] != steps:
        raise ValueError("Incomplete timing")
    if pair_replay:
        replay(trainer, dest / "pairing.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("chunk", type=int)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--steps", type=int, default=3)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--trace", action="store_true", help="compare update hashes, invalidates timing")
    mode.add_argument("--profile", action="store_true", help="measure phase times, PSI, and post-trim padding")
    mode.add_argument("--pair-replay", action="store_true", help="compare gradients on the final fixed rollout")
    args = parser.parse_args()
    main(
        args.root.resolve(),
        args.base.resolve(),
        args.chunk,
        args.batch,
        args.steps,
        trace=args.trace,
        profile=args.profile,
        pair_replay=args.pair_replay,
    )
