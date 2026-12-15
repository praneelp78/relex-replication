"""Branch from one immutable IAM checkpoint for each timed GRPO comparison."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from relex_replication.data import load_config, sha256_file


def recipe(size):
    cfg = load_config(Path(f"configs/qwen3_{size}.json"), "kk")
    if size == "8b":
        cfg["training"]["grpo"].update(
            gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    cfg["training"]["input_aware_muon"] = dict(damping=0.001, refresh=16, cpu_state=True)
    return cfg


def checkpoint(directory, step):
    path = directory / "resume" / f"checkpoint-{step}"
    required = [
        "optimizer.pt",
        "scheduler.pt",
        "model.safetensors",
        "trainer_state.json",
        *(f"rng_state_{i}.pth" for i in range(4)),
    ]
    if any(not (path / name).is_file() or not (path / name).stat().st_size for name in required):
        raise ValueError(f"Incomplete native checkpoint {path}")
    state = json.loads((path / "trainer_state.json").read_text())
    if state["global_step"] != step or len(state["log_history"]) != step:
        raise ValueError(f"Unexpected history in {path}")
    return path


def branch_recipe(size, share, gram, master, batch):
    cfg = recipe(size)
    training = cfg["training"]
    training["snapshot_steps"] = "500,600,700,800,900,1000" if size == "4b" else "600,700,800,900,1000"
    training["grpo"].update(max_steps=1000, save_steps=25, per_device_train_batch_size=batch)
    if share:
        training["trim_completion_padding"] = True
    options = dict(share_metrics=share, gpu_gram_budget_mb=gram, gpu_master_budget_mb=master)
    training["input_aware_muon"].update({k: v for k, v in options.items() if v})
    return cfg


def manifest(config):
    return dict(config=config, env="kk", world_size=4)


def prepare(root, size, name, *, share=False, gram=0, master=0, batch=1, production=False, restart=None):
    seed = root / f"seed-{size}"
    start = 500 if size == "8b" else 10
    warmup = name == "bootstrap"
    if warmup:
        if size != "4b" or share or gram or master or batch != 1 or production:
            raise ValueError("Bootstrap is only for the original 4B recipe")
        start = 0
    end = 1000 if production else (10 if warmup else (517 if size == "8b" else 21))
    dest = seed if warmup else root / size / name
    cfg = branch_recipe(size, share, gram, master, batch)
    if restart is not None:
        if not production or not start < restart < end:
            raise ValueError("Restart must be within the extension")
        if json.loads((dest / "run.json").read_text()) != manifest(cfg):
            raise ValueError("Cannot restart with a different recipe")
        start = restart
        checkpoint(dest, start)
    else:
        if not warmup:
            expected = recipe(size) if size == "8b" else branch_recipe(size, False, 0, 0, 1)
            if json.loads((seed / "run.json").read_text()) != manifest(expected):
                raise ValueError("Unexpected seed model or training recipe")
            source = checkpoint(seed, start)
        dest.mkdir(parents=True, exist_ok=False)
        (dest / "run.json").write_text(json.dumps(manifest(cfg), indent=2) + "\n")
        if warmup:
            from huggingface_hub import snapshot_download

            model = cfg["model"]
            snapshot_download(
                repo_id=model["id"],
                revision=model["revision"],
                local_dir=dest / "base_model",
                allow_patterns=["*.safetensors", "*.json", "*.txt", "*.model", "LICENSE"],
            )
            expected = [
                "4c807e2503d68ae373d508689d00a41f4b33f33c2536da97ab81a20caddc1241",
                "f4707585548b2fc75a6b1d732e8465c62040a8699903c32850781beeb9b27826",
                "c7b1aa8fb672de2e00423c99876926022e50b18d4f0d140670788510a27f9965",
            ]
            if [sha256_file(f) for f in sorted((dest / "base_model").glob("*.safetensors"))] != expected:
                raise ValueError("The pinned 4B model differs from the original three shards")
        else:
            (dest / "base_model").symlink_to(seed / "base_model", target_is_directory=True)
            # Checkpoint rotation may unlink files in the new tree. The seed has its own directory entries.
            shutil.copytree(source, dest / "resume" / source.name, copy_function=os.link)
    config_file = dest / "recipe.json"
    config_file.write_text(json.dumps({**cfg, "envs": {"kk": {}}}, indent=2) + "\n")
    if load_config(config_file, "kk") != cfg:
        raise ValueError("Config does not round-trip through the KK loader")
    spec = dict(
        size=size,
        output=str(dest),
        config=str(config_file),
        start=start,
        end=end,
        share=share,
        gram=gram,
        master=master,
        batch=batch,
        timing=str(dest / f"timing-{start}.jsonl"),
    )
    path = dest / f"spec-{start}.json"
    with path.open("x") as f:
        json.dump(spec, f, indent=2)
    return path


def launch(path):
    cmd = [
        sys.executable,
        "-m",
        "accelerate.commands.launch",
        "--multi_gpu",
        "--main_process_port",
        "0",
        "--num_machines",
        "1",
        "--num_processes",
        "4",
        "--mixed_precision",
        "bf16",
        "--dynamo_backend",
        "no",
        "-m",
        "experiments.iam_extension.worker",
        str(path),
    ]
    print("Starting", path.read_text(), flush=True)
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("size", choices=["4b", "8b"])
    parser.add_argument("name", choices=["bootstrap", "baseline", "shared", "lean", "batch2", "batch4", "long"])
    parser.add_argument("--gram", type=int, default=0)
    parser.add_argument("--master", type=int, default=0)
    parser.add_argument("--restart", type=int)
    args = parser.parse_args()
    if args.name == "long":
        choice = json.loads((args.root / args.size / "winner.json").read_text())
        opts = {k: choice[k] for k in ("share", "gram", "master", "batch")}
    else:
        opts = dict(
            share=args.name != "baseline" and args.name != "bootstrap",
            gram=args.gram,
            master=args.master,
            batch={"batch2": 2, "batch4": 4}.get(args.name, 1),
        )
    path = prepare(
        args.root.resolve(), args.size, args.name, **opts, production=args.name == "long", restart=args.restart
    )
    launch(path)


if __name__ == "__main__":
    main()
