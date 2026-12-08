"""Extend the Muon ray grid, then compare radius control to ordinary and tuned constant LR."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median
from types import SimpleNamespace

import numpy as np
import torch

from experiments.pretraining_rays import probe
from experiments.pretraining_rays.select import read_pilots, select


EXTENDED = (*probe.RADII, 0.1, 0.3, 1.0, 3.0, 10.0)
TARGETS = (9.0, 8.0, 7.75)
BASE_LR = 0.0003


def verify_replay(original, replay):
    for k in ("seed", "parameters", "lr", "batch", "steps", "context", "hidden_names",
              "training_tokens_sha256", "development_tokens_sha256"):
        if original[k] != replay[k]:
            raise ValueError(f"Muon replay disagrees on {k}")
    errors = []
    for a, b in zip(original["probes"], replay["probes"], strict=True):
        if a["step"] != b["step"]:
            raise ValueError("Mismatched probe steps")
        errors.extend(abs(x - y) for x, y in zip(a["unchanged_losses"], b["unchanged_losses"], strict=True))
        for left, right in zip(a["curve"], b["curve"][:len(a["curve"])], strict=True):
            if left["kind"] != right["kind"] or not math.isclose(left["target_radius"], right["target_radius"], rel_tol=0.005):
                raise ValueError("Mismatched original ray points")
            errors.extend(abs(x - y) for x, y in zip(left["losses"], right["losses"], strict=True))
    if max(errors) > 0.001:
        raise ValueError(f"Shared ray points differ by {max(errors)} nats/token")
    return max(errors)


@torch.no_grad()
def rescale_hidden(layers, before, factors, target):
    deltas = [layer.weight - base for layer, base in zip(layers, before, strict=True)]
    ordinary = max(probe.layer_radii(deltas, factors))
    if not (math.isfinite(ordinary) and ordinary > 0):
        raise FloatingPointError(f"Unusable ordinary update radius {ordinary}")
    scale = target / ordinary
    for layer, base, delta in zip(layers, before, deltas, strict=True):
        layer.weight.copy_(torch.add(base, delta, alpha=scale))
    return scale


def trajectory(blocks, method, value, phase, device, smoke=False):
    width, depth, batch, steps, eval_count = (32, 1, 2, 4, 2) if smoke else (128, 4, 8, 256, 16)
    if phase == "warmup":
        steps, eval_count = 2, 1
    length = blocks.shape[1] - 1
    train_end, dev_end = len(blocks) * 8 // 10, len(blocks) * 9 // 10
    check = phase == "confirm"
    train_hash, eval_hash = hashlib.sha256(), hashlib.sha256()
    train = probe.stream(blocks, steps, batch, 0, train_end, 4 if check else 3, device, train_hash)
    lo, hi = (dev_end, len(blocks)) if check else (train_end, dev_end)
    evaluation = list(probe.stream(blocks, eval_count, batch, lo, hi, 6 if check else 5, device, eval_hash))
    torch.manual_seed(1)
    model, hidden = probe.build_model(width, depth, length, device)
    layers = list(hidden.values())
    opt, aux = probe.make_optimizers(model, [l.weight for l in layers], "muon", BASE_LR)
    if method == "constant":
        opt.param_groups[0]["lr"] = BASE_LR * value
    elif method != "radius":
        raise ValueError(method)
    out = dict(phase=phase, method=method, value=value, status="complete", steps=steps,
               torch_version=str(torch.__version__), device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
               parameters=sum(p.numel() for p in model.parameters()), evaluation_tokens=eval_count*batch*length,
               evaluation_tokens_sha256=eval_hash.hexdigest(), curve=[], training_seconds=0., metric_seconds=0.)
    start = probe.now(device)

    def evaluate(step):
        with torch.no_grad():
            losses = [probe.language_loss(model, b).item() for b in evaluation]
        if not all(map(math.isfinite, losses)):
            raise FloatingPointError("Nonfinite evaluation loss")
        out["curve"].append(dict(step=step, tokens=step*batch*length, losses=losses,
                                 mean_loss=mean(losses), training_seconds=out["training_seconds"]))

    if check:
        evaluate(0)
    scales = []
    max_radius_relative_error = 0.
    for step in range(1, steps + 1):
        try:
            t = probe.now(device)
            tokens = next(train)
            if method == "radius":
                m = probe.now(device)
                before = [l.weight.detach().clone() for l in layers]
                factors = probe.current_factors(model, layers, tokens)
                out["metric_seconds"] += probe.now(device) - m
            model.zero_grad(set_to_none=True)
            loss = probe.language_loss(model, tokens)
            if not math.isfinite(loss.item()):
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            opt.step()
            aux.step()
            if method == "radius":
                m = probe.now(device)
                scales.append(rescale_hidden(layers, before, factors, value))
                if step in (1, steps):
                    d = [l.weight.detach() - w for l, w in zip(layers, before, strict=True)]
                    error = abs(max(probe.layer_radii(d, factors)) / value - 1)
                    if not math.isfinite(error) or error > 0.01:
                        raise FloatingPointError(f"Materialized update misses selected radius by {error:.3g}")
                    max_radius_relative_error = max(max_radius_relative_error, error)
                out["metric_seconds"] += probe.now(device) - m
            out["training_seconds"] += probe.now(device) - t
            if step == steps or (check and step % (1 if smoke else 16) == 0):
                evaluate(step)
        except (FloatingPointError, torch.linalg.LinAlgError) as error:
            out.update(status="diverged", failed_step=step, reason=str(error))
            break
    out.update(elapsed_seconds=probe.now(device) - start, training_tokens_sha256=train_hash.hexdigest())
    if scales:
        out.update(min_multiplier=min(scales), median_multiplier=median(scales), max_multiplier=max(scales),
                   max_verified_radius_relative_error=max_radius_relative_error)
    return out


def run_cell(root, blocks, method, value, phase, device):
    dest = root / phase / f"{method}-{value:.12g}.json"
    if not dest.exists():
        r = trajectory(blocks, method, value, phase, device)
        probe.write_result(dest, r)
    r = json.loads(dest.read_text())
    if (r["phase"], r["method"], r["value"]) != (phase, method, value):
        raise ValueError(f"Unexpected result at {dest}")
    print(phase, method, value, r["status"], r["curve"][-1]["mean_loss"] if r["curve"] else "", flush=True)
    return r


def verify_matched(cells):
    complete = [r for r in cells if r["status"] == "complete"]
    for field in ("evaluation_tokens_sha256", "training_tokens_sha256", "parameters", "steps"):
        if len({r[field] for r in complete}) != 1:
            raise ValueError(f"Unmatched completed trajectories on {field}")


def run(data, pilot, root, device):
    torch.set_float32_matmul_precision("highest")
    original = read_pilots(pilot)["muon"]
    if select(original)["decision"] != "extend-grid":
        raise ValueError("The initial Muon result does not call for extension")
    path = root / "muon-extended.json"
    if not path.exists():
        args = SimpleNamespace(arm="muon", lr=BASE_LR, smoke=False, device=str(device), data=data, radii=EXTENDED)
        probe.write_result(path, probe.run(args))
    replay = json.loads(path.read_text())
    decision = select(replay, EXTENDED)
    decision["max_original_loss_discrepancy"] = verify_replay(original, replay)
    probe.write_result(root / "extended-selection.json", decision)
    if decision["decision"] != "confirm":
        return

    # Match the two grids at the median ordinary radius on the selection steps.
    # Include the ordinary LR exactly. The check steps do not set grid spacing.
    reference = median(p["curve"][0]["target_radius"] for p in replay["probes"][::2])
    radii = sorted({*EXTENDED, reference})
    raw = np.memmap(data, mode="r", dtype="<u2")
    blocks = raw[:len(raw)//129*129].reshape(-1, 129)
    chosen = {}
    all_cells = []
    for method in ("constant", "radius"):
        grid = radii if method == "radius" else [r / reference for r in radii]
        cells = [run_cell(root, blocks, method, v, "development", device) for v in grid]
        all_cells.extend(cells)
        good = [r for r in cells if r["status"] == "complete"]
        if not good:
            raise ValueError(f"No finite development trajectory for {method}")
        best = min(good, key=lambda r: (r["curve"][-1]["mean_loss"], r["value"]))
        chosen[method] = best["value"]
    verify_matched(all_cells)
    boundaries = [m for m, v in chosen.items() if v in ((radii[0], radii[-1]) if m=="radius"
                                                        else (radii[0]/reference, radii[-1]/reference))]
    probe.write_result(root / "development-selection.json", dict(chosen=chosen, reference_radius=reference,
                       boundary_winners=boundaries, targets=TARGETS))
    if boundaries:
        return
    # Warm the full-shape Muon and metric kernels even after resuming from cached tuning cells.
    warmup = trajectory(blocks, "radius", reference, "warmup", device)
    if warmup["status"] != "complete":
        raise ValueError("Full-shape timing warmup failed")
    controls = {"ordinary": ("constant", 1.), "tuned_constant": ("constant", chosen["constant"]),
                "controlled_radius": ("radius", chosen["radius"])}
    result = {k: run_cell(root, blocks, m, v, "confirm", device) for k,(m,v) in controls.items()}
    verify_matched(result.values())
    readout = {}
    for name,r in result.items():
        crossings = {}
        for target in TARGETS:
            hit = next((p for p in r["curve"] if p["mean_loss"] <= target), None)
            crossings[str(target)] = None if hit is None else {k: hit[k] for k in ("step", "tokens", "training_seconds")}
        readout[name] = dict(status=r["status"], value=r["value"], first_crossings=crossings,
                             final_loss=r["curve"][-1]["mean_loss"] if r["status"]=="complete" else None,
                             training_seconds=r["training_seconds"], metric_seconds=r["metric_seconds"],
                             elapsed_seconds=r["elapsed_seconds"])
    probe.write_result(root / "confirmation.json", readout)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--pilot", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    a = p.parse_args()
    run(a.data, a.pilot, a.output, torch.device(a.device))
