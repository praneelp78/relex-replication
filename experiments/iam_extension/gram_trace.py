"""Locate the first differing GRPO inputs or update without saving model tensors."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from transformers import TrainerCallback

from experiments.iam_extension.sweep import write_json


def digest_tensors(named):
    result = hashlib.sha256()
    for name, tensor in named:
        if tensor is None:
            result.update(json.dumps([name, None]).encode())
            continue
        result.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode())
        result.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
    return result.hexdigest()


class GramTrace(TrainerCallback):
    """Diagnostic only. Hashing all weights and gradients invalidates timing."""

    def __init__(self, directory):
        self.directory = directory
        self.trace = {"updates": []}

    def on_train_begin(self, args, state, control, model, **kwargs):
        if state.global_step != 0 or args.world_size != 1:
            raise ValueError("Trace requires a fresh single-rank trial")
        self.trace["initial_policy"] = digest_tensors(model.named_parameters())

    def on_step_begin(self, args, state, control, **kwargs):
        self.batches = []

    def observe(self, inputs):
        # Hash post-trim model inputs in the exact order consumed by the loss.
        self.batches.append(
            dict(
                prompts=digest_tensors((k, inputs[k]) for k in ("prompt_ids", "prompt_mask")),
                completions=digest_tensors((k, inputs[k]) for k in ("completion_ids", "completion_mask")),
                advantages=digest_tensors([("advantages", inputs["advantages"])]),
            )
        )

    def on_pre_optimizer_step(self, args, state, control, model, **kwargs):
        if len(self.batches) != args.gradient_accumulation_steps:
            raise ValueError("Unexpected number of microbatches")
        row = dict(step=state.global_step + 1, batches=self.batches)
        if state.global_step == 0:
            row["gradients"] = digest_tensors((n, p.grad) for n, p in model.named_parameters())
        self.trace["updates"].append(row)

    def on_step_end(self, args, state, control, model, optimizer, **kwargs):
        row = self.trace["updates"][-1]
        if row["step"] != state.global_step:
            raise ValueError("Missing optimizer event")
        if state.global_step == 1:
            row["policy"] = digest_tensors(model.named_parameters())
            for key in ("factor", "master"):
                items = [
                    (n, optimizer.state[p][key])
                    for n, p in model.named_parameters()
                    if key in optimizer.state.get(p, {})
                ]
                if items:
                    row[key] = digest_tensors(items)
        write_json(self.directory / "trace.json", self.trace)


def differences(a, b):
    """List mismatches in causal order. Differences downstream can be consequences."""
    if not a["updates"] or len(a["updates"]) != len(b["updates"]):
        raise ValueError("Missing or partial trial")
    changed = []
    if a["initial_policy"] != b["initial_policy"]:
        changed.append("initial_policy")
    for step, (left, right) in enumerate(zip(a["updates"], b["updates"], strict=True), start=1):
        if left["step"] != step or right["step"] != step or not left["batches"]:
            raise ValueError(f"Missing microbatches at step {step}")
        for field in ("prompts", "completions", "advantages"):
            mismatch = [
                i
                for i, (x, y) in enumerate(zip(left["batches"], right["batches"], strict=True))
                if x[field] != y[field]
            ]
            if mismatch:
                changed.append(f"step {step} {field}, differing microbatches {mismatch}")
        if step == 1:
            for field in ("gradients", "factor", "master", "policy"):
                if left[field] != right[field]:
                    changed.append(f"step {step} {field}")
    return changed


def report(paths):
    traces = []
    original = None
    for folder, chunk in zip(paths, (1, 1, 16), strict=True):
        manifest = json.loads((folder / "run.json").read_text())
        training = manifest["config"]["training"]
        if training["input_aware_muon"].pop("gram_chunk", 1) != chunk:
            raise ValueError("Expected two unchanged arms followed by a staged arm")
        if original is None:
            original = manifest
        if manifest != original:
            raise ValueError("Incompatible recipes")
        steps = training["grpo"]["max_steps"]
        trace = json.loads((folder / "trace.json").read_text())
        final = json.loads((folder / "final.json").read_text())
        if steps < 2 or len(trace["updates"]) != steps or final["steps"] != steps:
            raise ValueError("Incomplete run")
        traces.append((trace, final["policy_sha256"]))
    rows = []
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        x, y = traces[i], traces[j]
        rows.append(
            dict(
                trials=[str(paths[i]), str(paths[j])],
                differences=differences(x[0], y[0]),
                final_policy_identical=x[1] == y[1],
            )
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs=3, type=Path, help="Original, unchanged repeat, staged")
    print(json.dumps(report(parser.parse_args().paths), indent=2))
