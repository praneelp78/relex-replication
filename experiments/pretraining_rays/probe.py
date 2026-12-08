"""Measure fresh-batch loss along hidden-weight update rays during LM pretraining."""
import argparse
import hashlib
import json
import math
import time
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from relex_replication.input_aware_muon import InputAwareMuon, metric_factor


RADII = (0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03)
PROBE_STEPS = (1, 8, 16, 33, 72, 128, 241, 256)
ARMS = ("adamw", "muon", "input-aware-muon")


def stream(blocks, count, batch, lo, hi, seed, device, digest=None):
    # One block contains T+1 tokens so both the inputs and next-token targets
    # stay inside the same record. A given block can appear only once in a split.
    rng = np.random.default_rng(seed)
    ids = rng.choice(hi - lo, size=count * batch, replace=False).reshape(count, batch) + lo
    for index in ids:
        records = blocks[index]
        if digest is not None:
            digest.update(records.tobytes())
        yield torch.from_numpy(records.astype(np.int64)).to(device)


def language_loss(model, tokens):
    logits = model(tokens[:, :-1], use_cache=False).logits
    return torch.nn.functional.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].reshape(-1))


def make_optimizers(model, matrices, arm, lr):
    if arm == "input-aware-muon":
        return [InputAwareMuon(model, set(), lr=lr, weight_decay=0)]
    if arm == "adamw":
        return [torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0)]
    matrices = set(matrices)
    auxiliary = [p for p in model.parameters() if p not in matrices]
    return [torch.optim.Muon([p for p in model.parameters() if p in matrices], lr=lr, weight_decay=0),
            torch.optim.AdamW(auxiliary, lr=lr, weight_decay=0)]


@torch.no_grad()
def current_factors(model, layers, tokens):
    grams = {}

    def collect(module, args):
        inputs = args[0].reshape(-1, module.in_features).float()
        grams[module] = (inputs.T @ inputs) / len(inputs)

    hooks = [layer.register_forward_pre_hook(collect) for layer in layers]
    try:
        model.model(tokens[:, :-1], use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    return [metric_factor(grams[layer], damping=0.001) for layer in layers]


def layer_radii(deltas, factors):
    # W is [out, in], Sigma = L L^T. The normalized operator radius is
    # ||delta_W L||_2 * sqrt(in / out), in the convention of the IAM update.
    return [torch.linalg.matrix_norm(d @ f, ord=2).item() * math.sqrt(d.shape[1] / d.shape[0])
            for d, f in zip(deltas, factors, strict=True)]


@torch.no_grad()
def loss_curve(model, layers, before, factors, fresh_batches, optimizer_factors=None, radii_grid=RADII):
    ordinary = [layer.weight.clone() for layer in layers]
    deltas = [w - base for w, base in zip(ordinary, before, strict=True)]
    radii = layer_radii(deltas, factors)
    stored_radii = None if optimizer_factors is None else layer_radii(deltas, optimizer_factors)
    radius = max(radii)
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("Expected a positive finite ordinary hidden-update radius")
    candidates = [("ordinary", radius, 1.0), ("auxiliary-only", 0.0, 0.0)]
    candidates.extend(("fixed-radius", target, target / radius) for target in radii_grid)
    results = []
    try:
        for kind, target, scale in candidates:
            if kind != "ordinary":
                for layer, base, d in zip(layers, before, deltas, strict=True):
                    layer.weight.copy_(torch.add(base, d, alpha=scale))
            actual = radius if kind == "ordinary" else max(layer_radii(
                [layer.weight - base for layer, base in zip(layers, before, strict=True)], factors))
            if not math.isclose(actual, target, rel_tol=0.01, abs_tol=1e-9):
                raise ValueError(f"Realized radius {actual} missed the target {target}")
            losses = [language_loss(model, batch).item() for batch in fresh_batches]
            if not all(map(math.isfinite, losses)):
                raise FloatingPointError(f"Nonfinite fresh-batch loss at {kind}, radius {target}")
            results.append(dict(kind=kind, target_radius=target, realized_radius=actual, multiplier=scale, losses=losses))
    finally:
        for layer, weight in zip(layers, ordinary, strict=True):
            layer.weight.copy_(weight)
    return radii, stored_radii, results


def now(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def build_model(width, layers, length, device):
    config = LlamaConfig(vocab_size=50257, hidden_size=width, intermediate_size=3 * width,
                         num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=4,
                         max_position_embeddings=length, attention_dropout=0.0, tie_word_embeddings=True)
    model = LlamaForCausalLM(config).to(device)
    model.train()
    hidden = {name: layer for name, layer in model.named_modules()
              if isinstance(layer, torch.nn.Linear) and layer is not model.get_output_embeddings()}
    return model, hidden


def run(args):
    smoke = args.smoke
    device = torch.device(args.device)
    torch.manual_seed(1)
    torch.set_float32_matmul_precision("highest")
    width, layers, length, batch = (32, 1, 16, 2) if smoke else (128, 4, 128, 8)
    steps = 3 if smoke else 256
    milestones = (1, 3) if smoke else PROBE_STEPS
    fresh_count = 2 if smoke else 4
    raw = np.memmap(args.data, mode="r", dtype="<u2")
    blocks = raw[:len(raw) // (length + 1) * (length + 1)].reshape(-1, length + 1)
    train_end, dev_end = len(blocks) * 8 // 10, len(blocks) * 9 // 10
    train_hash, dev_hash = hashlib.sha256(), hashlib.sha256()
    train = stream(blocks, steps, batch, 0, train_end, 1, device, train_hash)
    dev = stream(blocks, len(milestones) * fresh_count, batch, train_end, dev_end, 2, device, dev_hash)
    model, hidden = build_model(width, layers, length, device)
    optimizers = make_optimizers(model, [layer.weight for layer in hidden.values()], args.arm, args.lr)
    work = dict(arm=args.arm, seed=1, lr=args.lr, steps=steps, batch=batch, context=length, smoke=smoke,
                parameters=sum(p.numel() for p in model.parameters()), token_file_bytes=raw.nbytes,
                train_end_block=train_end, dev_end_block=dev_end, torch_version=str(torch.__version__),
                device=str(device), device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                hidden_names=list(hidden), history=[], probes=[])
    start = now(device)
    for step in range(1, steps + 1):
        tokens = next(train)
        if step in milestones:
            measurement_start = now(device)
            fresh = [next(dev) for _ in range(fresh_count)]
            with torch.no_grad():
                unchanged = [language_loss(model, b).item() for b in fresh]
                before = [layer.weight.detach().clone() for layer in hidden.values()]
                factors = current_factors(model, hidden.values(), tokens)
            preprobe_seconds = now(device) - measurement_start
        step_start = now(device)
        model.zero_grad(set_to_none=True)
        observe = (optimizers[0].observe(torch.ones_like(tokens[:, :-1], dtype=torch.bool))
                   if args.arm == "input-aware-muon" else nullcontext())
        with observe:
            loss = language_loss(model, tokens)
        loss.backward()
        for optimizer in optimizers:
            optimizer.step()
        step_seconds = now(device) - step_start
        value = loss.item()
        if not math.isfinite(value):
            raise FloatingPointError(f"Nonfinite training loss at step {step}")
        work["history"].append(dict(step=step, training_loss=value, training_seconds=step_seconds))
        if step in milestones:
            post_start = now(device)
            stored = ([optimizers[0].state[layer.weight]["factor"] for layer in hidden.values()]
                      if args.arm == "input-aware-muon" else None)
            radii, stored_radii, curve = loss_curve(model, hidden.values(), before, factors, fresh, stored, args.radii)
            work["probes"].append(dict(step=step, unchanged_losses=unchanged, layer_radii=radii,
                                       optimizer_metric_radii=stored_radii,
                                       curve=curve, diagnostic_seconds=preprobe_seconds + now(device) - post_start))
            print(f"{args.arm} {step}/{steps}: loss={value:.4f}, ordinary radius={max(radii):.6g}", flush=True)
    work["elapsed_seconds"] = now(device) - start
    work["training_tokens_sha256"] = train_hash.hexdigest()
    work["development_tokens_sha256"] = dev_hash.hexdigest()
    return work


def write_result(output, result):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        path = Path(temp) / "result.json"
        path.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
        path.replace(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--lr", type=float, default=0.0003)
    p.add_argument("--radii", type=float, nargs="+", default=RADII, help="absolute radii for the fresh-batch probes")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if not math.isfinite(args.lr) or args.lr <= 0:
        p.error("--lr must be finite and positive")
    if any(not math.isfinite(r) or r <= 0 for r in args.radii) or len(set(args.radii)) != len(args.radii):
        p.error("--radii must be distinct, finite and positive")
    write_result(args.output, run(args))
