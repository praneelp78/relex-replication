"""Partition one completed article grid across the GPUs in an Engram allocation."""

import argparse
import os
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from experiments.evaluate_grid import variants
from relex_replication.data import load_config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--size", choices=["1.5b", "4b", "8b"], required=True)
    p.add_argument("--env", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    filename = "qwen25_math_1.5b" if args.size == "1.5b" else f"qwen3_{args.size}"
    config = load_config(Path(f"configs/{filename}.json"), args.env)
    tp = config["evaluation"]["vllm"]["tensor_parallel_size"]
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = visible.split(",") if visible else list(map(str, range(torch.cuda.device_count())))
    if len(devices) < tp:
        raise ValueError(f"evaluation requires {tp} GPUs")
    groups = [devices[i:i + tp] for i in range(0, len(devices) - tp + 1, tp)]
    command = [sys.executable, "-m", "experiments.evaluate_grid", "--run", str(args.run), "--size", args.size,
               "--output", str(args.output)]
    if tp > 1:
        command.append("--disable-vllm-custom-all-reduce")

    def evaluate(devices, names):
        if names:
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(devices)}
            if tp > 1:
                # The spawned engine on Slinky lost NCCL_P2P_DISABLE. Supply the same
                # transport settings through NCCL's config file as well.
                env.update(NCCL_P2P_DISABLE="1", NCCL_IB_DISABLE="1",
                           NCCL_CONF_FILE=str(Path(__file__).resolve().with_name("nccl.conf")))
            subprocess.run([*command, "--only", *names], check=True, env=env)

    # A complete shared base is needed by every paired repair analysis.
    if not (args.output / "base/summary.json").exists():
        evaluate(groups[0], ["base"])
    pending = [name for name, _, _ in variants(args.size, args.env)
               if name != "base" and not (args.output / name / "repairs.json").exists()]
    # Reuse the same FP32 direction and coefficient history across scales and horizons.
    prefixes = Counter(flags[flags.index("--prefix") + 1] for name, _, flags in variants(args.size, args.env)
                       if name in pending and "--prefix" in flags)
    for prefix, uses in prefixes.items():
        if uses > 1:
            (args.run / "grid-models" / "prefix-factors" / prefix).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=len(groups)) as pool:
        futures = [pool.submit(evaluate, group, pending[index::len(groups)]) for index, group in enumerate(groups)]
        for future in futures:
            future.result()


if __name__ == "__main__":
    main()
