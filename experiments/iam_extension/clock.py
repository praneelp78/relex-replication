"""Synchronized GRPO update timing, including sampling and optimization."""

import json
import math
import time
from pathlib import Path

import torch
import torch.distributed as dist
from transformers import TrainerCallback


def peak_tflops(name):
    # NVIDIA H100 datasheet, BF16 tensor cores, dense (half the sparse rating).
    if "H100" in name and "PCIe" in name:
        return 756.5
    if "H100" in name and ("SXM" in name or "80GB HBM3" in name):
        return 989.5
    raise ValueError(f"Unrecognized device for MFU: {name}")


def mfu(tokens, params, seconds, ranks, peak):
    # Useful-work proxy: one rollout forward and one policy forward/backward.
    return 8 * params * tokens / (seconds * ranks * peak * 1e12)


class UpdateClock(TrainerCallback):
    def __init__(self, path, start, horizon=1000, *, adamw=False, prompts=None):
        self.path = Path(path)
        self.start = start
        self.horizon = horizon
        self.adamw = adamw
        self.prompts = prompts

    def check_optimizer(self, optimizer, step):
        if self.adamw:
            if step == 0 and not optimizer.state:
                return  # AdamW initializes both moments on the first update.
            count = sum(len(group["params"]) for group in optimizer.param_groups)
            if not count or len(optimizer.state) != count or any(
                float(s["step"]) != step for s in optimizer.state.values()
            ):
                raise ValueError("AdamW moment steps disagree with Trainer")
        elif any(g["step_index"] != step or g["refresh"] != 16 for g in optimizer.param_groups):
            raise ValueError("IAM step or refresh phase disagrees with Trainer")

    def on_train_begin(self, args, state, control, model, optimizer, **kwargs):
        if state.global_step != self.start or state.max_steps != self.horizon:
            raise ValueError(f"Wrong restart or horizon: {state.global_step}, {state.max_steps}")
        self.check_optimizer(optimizer, self.start)
        if args.world_size != 4 or args.gradient_accumulation_steps * args.per_device_train_batch_size != 64:
            raise ValueError("Expected 256 completions across four GPUs")
        # Trainer restores the old save cadence after it has computed the new one.
        state.compute_steps(args, state.max_steps)
        # Exclude the embedding lookup, include the untied language-model head.
        self.params = sum(p.numel() for p in model.parameters()) - model.get_input_embeddings().weight.numel()
        self.device = torch.cuda.get_device_name()
        self.peak = peak_tflops(self.device)
        self.tokens = state.num_input_tokens_seen
        self.ready = False
        self.wall = time.monotonic()

    def on_step_begin(self, args, state, control, **kwargs):
        torch.cuda.synchronize()
        dist.barrier()
        torch.cuda.reset_peak_memory_stats()
        self.begin = time.monotonic()

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        torch.cuda.synchronize()
        self.before_optim = time.monotonic()

    def on_step_end(self, args, state, control, optimizer, **kwargs):
        torch.cuda.synchronize()
        end = time.monotonic()
        elapsed = end - self.begin
        tokens = int(state.num_input_tokens_seen - self.tokens)
        self.tokens = state.num_input_tokens_seen
        self.check_optimizer(optimizer, state.global_step)
        if tokens <= 0:
            raise ValueError("Missing rollout")
        values = torch.tensor(
            [elapsed, end - self.before_optim, torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()],
            device=args.device,
            dtype=torch.float64,
        )
        dist.all_reduce(values, op=dist.ReduceOp.MAX)
        seconds, optim, allocated, reserved = values.tolist()
        self.row = dict(
            step=state.global_step,
            refresh=not self.adamw and (state.global_step - 1) % 16 == 0,
            seconds=seconds,
            optimizer_seconds=optim,
            tokens=tokens,
            device=self.device,
            params=self.params,
            peak_tflops=self.peak,
            ranks=args.world_size,
            mfu=mfu(tokens, self.params, seconds, args.world_size, self.peak),
            peak_allocated_gib=allocated / 2**30,
            peak_reserved_gib=reserved / 2**30,
            elapsed=end - self.wall,
        )
        self.ready = True

    def on_log(self, args, state, control, logs, **kwargs):
        if not self.ready or "reward" not in logs:
            return
        self.ready = False
        fields = ("loss", "grad_norm", "reward", "reward_std", "completions/mean_length", "learning_rate")
        if not all(math.isfinite(float(logs[k])) for k in fields):
            raise FloatingPointError(f"Nonfinite GRPO metrics at {state.global_step}")
        generated = logs["completions/mean_length"] * 256
        if self.prompts is not None and self.row["tokens"] - generated != self.prompts[state.global_step]:
            raise ValueError(f"Wrong prompt token total at {state.global_step}")
        if state.is_world_process_zero:
            if not 0 < generated < self.row["tokens"] or not float(generated).is_integer():
                raise ValueError("Inconsistent generated token count")
            self.row.update({k: float(logs[k]) for k in fields}, generated=int(generated))
            with self.path.open("a") as stream:
                print(json.dumps(self.row, allow_nan=False), file=stream)
