"""Replay an already scored GRPO batch on one frozen policy, without optimizer steps."""

import math
import time

import torch

from experiments.iam_extension.gram_profile import padding
from experiments.iam_extension.sweep import write_json
from relex_replication.train import trim_completion_padding


def pair_by_length(batches):
    """Reorder whole examples after reward grouping. Expect untrimmed TRL text batches."""
    masks = torch.cat([b["completion_mask"] for b in batches])
    if len(masks) != 2 * len(batches) or any(len(b["completion_mask"]) != 2 for b in batches):
        raise ValueError("Expected pairs of completions")
    order = masks.sum(dim=1).argsort(stable=True)
    result = [{} for _ in batches]
    for key in batches[0]:
        values = [b[key] for b in batches]
        if all(v is None for v in values):
            parts = values
        elif not all(isinstance(v, torch.Tensor) for v in values):
            raise ValueError(f"Unsupported GRPO field {key}")
        elif values[0].ndim == 0:
            # TRL passes the same scalar token count to each microbatch.
            if not all(v is values[0] for v in values):
                raise ValueError(f"Non-shared scalar {key}")
            parts = values
        else:
            if any(v.size(0) != 2 for v in values):
                raise ValueError(f"Misaligned GRPO field {key}")
            parts = torch.cat(values).index_select(0, order.to(values[0].device)).split(2)
        for batch, value in zip(result, parts, strict=True):
            batch[key] = value
    return result


def gradient_comparison(params, reference):
    """Stream the reference from CPU. Bound temporary storage even for the output head."""
    products = []
    for p, ref in zip(params, reference, strict=True):
        current = p.grad.flatten().split(8 << 20)
        for a, b in zip(current, ref.flatten().split(8 << 20), strict=True):
            x, y = a.float(), b.to(a.device, dtype=torch.float32)
            products.append(torch.stack([x @ x, y @ y, x @ y, (x - y).square().sum()]))
    xx, yy, xy, dd = torch.stack(products).double().sum(dim=0).tolist()
    if not all(math.isfinite(v) for v in (xx, yy, xy, dd)) or min(xx, yy) <= 0:
        raise ValueError("Nonfinite or empty policy gradient")
    return dict(norm=math.sqrt(xx), cosine=xy / math.sqrt(xx * yy), relative_l2=math.sqrt(dd / yy))


def replay(trainer, path):
    """Time the policy phase only, with two warmups then a balanced A/B/B/A comparison."""
    batches = trainer._buffered_inputs
    group = trainer.iam.param_groups[0]
    if (
        trainer.args.world_size != 1
        or trainer.loss_type != "grpo"
        or not batches
        or len(batches) != trainer.current_gradient_accumulation_steps
        or group["step_index"] % group["refresh"] == 0
    ):
        raise ValueError("Replay requires a full, single-rank GRPO batch between IAM refreshes")
    model = trainer.model
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    versions = [p._version for p in params]
    device = params[0].device
    reference = None
    results = []
    for i, paired in enumerate((False, True, False, True, True, False)):
        model.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = time.monotonic()
        inputs = pair_by_length(batches) if paired else batches
        losses = []
        for batch in inputs:
            with trainer.compute_loss_context_manager():
                loss = trainer.compute_loss(model, batch)
            loss.backward()
            losses.append(loss.detach())
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds = time.monotonic() - start
        peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        if [p._version for p in params] != versions or any(p.grad is None for p in params):
            raise ValueError("Weights changed or missing gradients during replay")
        if reference is None:
            reference = [p.grad.detach().to("cpu", copy=True) for p in params]
        trimmed = [trim_completion_padding(b) for b in inputs]
        counts = padding([(b["prompt_mask"], b["completion_mask"]) for b in trimmed])
        if paired and counts["completion_slots"] != counts["sorted_completion_slots"]:
            raise ValueError("Observed pairing disagrees with projected slots")
        row = dict(
            warmup=i < 2,
            paired=paired,
            seconds=seconds,
            peak_bytes=peak,
            loss=torch.stack(losses).sum().item(),
            padding=counts,
            gradient=gradient_comparison(params, reference),
        )
        results.append(row)
        write_json(path, results)
        print("Fixed rollout", row, flush=True)
    model.zero_grad(set_to_none=True)
