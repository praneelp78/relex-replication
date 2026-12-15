"""Measure the single-rank GRPO critical path without reordering any samples."""

import time
from pathlib import Path

import torch


def current_cgroup():
    try:
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            if line.startswith("0::/"):
                group = Path("/sys/fs/cgroup") / line.removeprefix("0::/")
                if ".." not in group.parts:
                    return group
    except OSError:
        pass
    return None


def pressure(group):
    """Cgroup-v2 'some' counters in microseconds. Missing PSI is unknown, not zero."""
    result = {}
    for resource in ("cpu", "io", "memory"):
        total = None
        if group is not None:
            try:
                for line in (group / f"{resource}.pressure").read_text().splitlines():
                    if line.startswith("some "):
                        total = int(line.split("total=")[-1])
            except (OSError, ValueError):
                pass
        result[resource] = total
    return result


def interval(start, end):
    seconds = end[0] - start[0]
    if seconds <= 0:
        raise ValueError("Invalid phase duration")
    ratios = {}
    for name, a in start[1].items():
        b = end[1][name]
        ratios[name] = (b - a) / (seconds * 1e6) if a is not None and b is not None and b >= a else None
    return {"seconds": seconds, "psi_some": ratios}


def padding(masks):
    """Compare post-trim slots to a length-sorted projection at the same batch size.

    Text-only rollouts have contiguous, right-padded completions. The longest
    rollout retains the original width. Keep all left-padded prompt columns.
    """
    batch = masks[0][0].size(0)
    if any(p.size(0) != batch or c.size(0) != batch for p, c in masks):
        raise ValueError("Unequal microbatches")
    prompts = torch.stack([p.sum() for p, _ in masks]).sum()
    lengths = torch.cat([c.sum(dim=1) for _, c in masks]).tolist()
    cap = max(c.size(1) for _, c in masks)
    maxima = sorted(lengths)[batch - 1 :: batch]
    projected = sum(batch * min(cap, max(128, (n + 127) // 128 * 128)) for n in maxima)
    return dict(
        prompt_tokens=prompts.item(),
        completion_tokens=sum(lengths),
        prompt_slots=sum(p.numel() for p, _ in masks),
        completion_slots=sum(c.numel() for _, c in masks),
        sorted_completion_slots=projected,
    )


class PhaseProfile:
    """Split at the first post-trim loss input, then immediately before optimizer.step."""

    def __init__(self):
        self.group = current_cgroup()

    def start(self, begin):
        self.begin = begin, pressure(self.group)
        self.masks = []

    def observe(self, inputs):
        if not self.masks:
            torch.cuda.synchronize()
            self.first_loss = time.monotonic(), pressure(self.group)
        self.masks.append((inputs["prompt_mask"].detach(), inputs["completion_mask"].detach()))

    def before_optimizer(self, optim):
        self.optim = optim, pressure(self.group)

    def finish(self, end, expected_batches):
        stop = end, pressure(self.group)
        if len(self.masks) != expected_batches:
            raise ValueError("Missing loss inputs")
        row = dict(
            rollout_and_prep=interval(self.begin, self.first_loss),
            policy_and_backward=interval(self.first_loss, self.optim),
            optimizer_and_scheduler=interval(self.optim, stop),
            padding=padding(self.masks),
        )
        self.masks.clear()
        return row
