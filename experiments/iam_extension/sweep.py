"""Time full GRPO updates from matched seeds before committing to the longer run."""

import argparse
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

from experiments.iam_extension.run import branch_recipe, checkpoint, manifest


def window(rows):
    seconds = sum(r["seconds"] for r in rows)
    return dict(
        first=rows[0]["step"],
        last=rows[-1]["step"],
        seconds=seconds,
        optimizer_seconds=sum(r["optimizer_seconds"] for r in rows),
        generated=sum(r["generated"] for r in rows),
        tokens=sum(r["tokens"] for r in rows),
        mfu=sum(r["mfu"] * r["seconds"] for r in rows) / seconds,
    )


def summarize(rows, size):
    start, end = (500, 517) if size == "8b" else (10, 21)
    if [r["step"] for r in rows] != list(range(start + 1, end + 1)):
        raise ValueError("Missing, repeated or out-of-order updates")
    for r in rows:
        if r["refresh"] != ((r["step"] - 1) % 16 == 0) or r["ranks"] != 4:
            raise ValueError("Unexpected refresh or rank count")
        if not (
            0 < r["optimizer_seconds"] <= r["seconds"]
            and 0 < r["generated"] < r["tokens"]
            and r["mfu"] > 0
            and r["grad_norm"] >= 0
            and r["learning_rate"] > 0
        ):
            raise ValueError("Invalid timing or training data")
        if not all(math.isfinite(r[k]) for k in ("seconds", "mfu", "loss", "grad_norm", "reward", "reward_std")):
            raise ValueError("Nonfinite training data")

    # Omit startup. Report the last two contiguous five-step blocks, but use
    # every steady-state sample to estimate a full 15 + 1 refresh cycle.
    regular = [r for r in rows[1:] if not r["refresh"]]
    (refresh,) = [r for r in rows[1:] if r["refresh"]]

    def cycle(key):
        return 15 * mean(r[key] for r in regular) + refresh[key]

    seconds = cycle("seconds")
    return dict(
        ordinary=window(rows[-10:-5]),
        with_refresh=window(rows[-5:]),
        refresh_seconds=refresh["seconds"],
        cycle_seconds=seconds,
        tokens_per_second=cycle("tokens") / seconds,
        allocated_gib=max(r["peak_allocated_gib"] for r in rows),
        reserved_gib=max(r["peak_reserved_gib"] for r in rows),
        prompt_tokens=[r["tokens"] - r["generated"] for r in rows],
        elapsed=rows[-1]["elapsed"],
    )


def read_pilot(directory, size):
    start = 500 if size == "8b" else 10
    spec = json.loads((directory / f"spec-{start}.json").read_text())
    opts = {k: spec[k] for k in ("share", "gram", "master", "batch")}
    if json.loads((directory / "run.json").read_text()) != manifest(branch_recipe(size, **opts)):
        raise ValueError(f"Unexpected recipe in {directory}")
    rows = [json.loads(line) for line in (directory / f"timing-{start}.jsonl").read_text().splitlines()]
    return dict(name=directory.name, **opts, **summarize(rows, size))


def choose(reports):
    baseline = reports[0]
    accepted = [baseline]
    for r in reports[1:]:
        if r["prompt_tokens"] != baseline["prompt_tokens"]:
            raise ValueError(f"Unmatched prompt stream for {r['name']}")
        # Avoid selecting a configuration merely because it decoded shorter answers.
        if (
            r["cycle_seconds"] <= 0.97 * baseline["cycle_seconds"]
            and r["tokens_per_second"] >= 1.03 * baseline["tokens_per_second"]
        ):
            accepted.append(r)
    return min(accepted, key=lambda r: r["cycle_seconds"])


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def run_command(root, size, name, *args):
    return [sys.executable, "-m", "experiments.iam_extension.run", str(root), size, name, *args]


def pilot_failure(log):
    """Recognize capacity failures of optional pilots. Never suppress a failed factorization."""
    if "CUDA out of memory" in log or "torch.OutOfMemoryError:" in log:
        return "CUDA out of memory"
    # A cuSOLVER handle is allocated outside PyTorch's allocator. A nearly
    # full pool can prevent its creation before the first Cholesky call.
    if "memory allocation failed with OOM" in log and any(
        "CUSOLVER_STATUS_INTERNAL_ERROR" in line and "cusolverDnCreate(handle)" in line for line in log.splitlines()
    ):
        return "cuSOLVER handle creation failed after allocator warnings"
    return None


def tune(root, size):
    folder = root / size
    baseline = read_pilot(folder / "baseline", size)
    reports = [baseline]
    # On these 80 GiB cards leave space outside the PyTorch pool for NCCL,
    # allocator growth, and longer sequences. Count peak refresh usage too.
    spare = max(0, min(10, math.floor(66 - baseline["reserved_gib"])))
    master = min(2, spare // 3) * 1024
    gram = spare * 1024 - master
    for name in ("shared", "lean", "batch2", "batch4"):
        if name == "lean" and len(reports) > 1:
            continue
        if name == "batch4" and (
            reports[-1]["allocated_gib"] > 51 or reports[-1]["cycle_seconds"] >= reports[-2]["cycle_seconds"]
        ):
            break
        directory = folder / name
        failure = folder / f"{name}-failed.json"
        if (folder / f"{name}-oom.json").exists():
            failure = folder / f"{name}-oom.json"
        if not directory.exists() and not failure.exists():
            cmd = run_command(root, size, name, "--gram", str(gram), "--master", str(master))
            log = root / "logs" / f"{size}-{name}.log"
            print("Testing", cmd, flush=True)
            with log.open("x") as stream:
                proc = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT)
            if proc.returncode:
                reason = pilot_failure(log.read_text(errors="replace"))
                if not reason:
                    proc.check_returncode()
                write_json(failure, dict(log=str(log), returncode=proc.returncode, reason=reason))
        if failure.exists():
            print(name, json.loads(failure.read_text()).get("reason", "CUDA out of memory"), flush=True)
            if name == "shared" and spare:
                gram = master = 0
                continue
            break
        reports.append(read_pilot(directory, size))
        write_json(folder / "pilots.json", reports)
        print("Completed", reports[-1], flush=True)
    winner = choose(reports)
    write_json(folder / "winner.json", dict(**winner, trials=reports))
    print("Selected", winner, flush=True)


def evaluate(folder, size, *, steps=None):
    cfg = branch_recipe(size, False, 0, 0, 1)
    tp = cfg["evaluation"]["vllm"]["tensor_parallel_size"]
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3").split(",")
    if len(devices) != 4 or tp != 2:
        raise ValueError("Expected two independent TP2 evaluation groups")
    if steps is None:
        steps = cfg["training"]["snapshot_steps"].split(",")

    def score(group):
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=",".join(devices[group * tp : (group + 1) * tp]),
            VLLM_USE_FLASHINFER_SAMPLER="0",
            NCCL_CONF_FILE=str(Path("experiments/engram/nccl.conf").resolve()),
        )
        for step in steps[group::2]:
            model = folder / "long" / "trajectory" / f"global_step_{step}"
            output = folder / "eval" / f"raw-{step}"
            if not (output / "summary.json").exists():
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "relex_replication.evaluate",
                        "--env",
                        "kk",
                        "--config",
                        f"configs/qwen3_{size}.json",
                        "--disable-vllm-custom-all-reduce",
                        "--model",
                        str(model),
                        "--output",
                        str(output),
                    ],
                    env=env,
                    check=True,
                )
            if json.loads((output / "summary.json").read_text())["questions"] != 498:
                raise ValueError(f"Incomplete evaluation at {step}")

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(score, range(2)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("size", choices=["4b", "8b"])
    parser.add_argument("phase", choices=["sweep", "resume", "evaluate"])
    args = parser.parse_args()
    folder = args.root / args.size
    if args.phase == "sweep":
        tune(args.root, args.size)
        subprocess.run(run_command(args.root, args.size, "long"), check=True)
    elif args.phase == "resume":
        step = str(int(os.environ["RESTART_STEP"]))
        subprocess.run(run_command(args.root, args.size, "long", "--restart", step), check=True)
    checkpoint(folder / "long", 1000)
    evaluate(folder, args.size)


if __name__ == "__main__":
    main()
