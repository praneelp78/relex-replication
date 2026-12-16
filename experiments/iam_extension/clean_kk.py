"""Fresh 4B optimizer comparison with a shared, answer-only Knights and Knaves reward."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments.iam_extension.run import branch_recipe, checkpoint, launch, manifest
from experiments.iam_extension.sweep import write_json
from relex_replication.data import load_config, sha256_file
from relex_replication.envs import get_env

ARMS = ("iam", "adamw")
EVAL_STEPS = (25, 75, 150, 250, 375, 500)
HORIZON = EVAL_STEPS[-1]


def recipe(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    cfg = branch_recipe("4b", True, 8192, 2048, 2)
    cfg["data"]["kk_protocol"] = "exact-v1"
    training = cfg["training"]
    training.update(world_size=4, snapshot_steps=",".join(map(str, EVAL_STEPS)))
    training["grpo"]["max_steps"] = HORIZON
    if arm == "adamw":
        del training["input_aware_muon"]
        training["adamw_cpu_state"] = True
    return cfg


def prompt_plan(base):
    import torch
    from transformers import AutoTokenizer

    cfg = recipe("iam")
    env = get_env("kk", cfg)
    rows = env.rows(cfg, "train")
    if len(rows) != 4500:
        raise ValueError("Incomplete training split")
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    tokens = tokenizer([r["prompt"] for r in rows], add_special_tokens=False)["input_ids"]
    lengths = list(map(len, tokens))
    if max(lengths) > cfg["data"]["max_prompt_tokens"]:
        raise ValueError("Prompt too long")
    rng = torch.Generator().manual_seed(1)
    lines = ["step\tprompt_tokens\tordered_ids_sha256\n"]
    while len(lines) <= HORIZON:
        order = torch.randperm(len(rows), generator=rng).tolist()
        for offset in range(0, len(rows) - 31, 32):
            ids = order[offset : offset + 32]
            digest = hashlib.sha256("".join(rows[i]["question_id"] + "\n" for i in ids).encode()).hexdigest()
            lines.append(f"{len(lines)}\t{8 * sum(lengths[i] for i in ids)}\t{digest}\n")
    return "".join(lines[: HORIZON + 1])


def read(path):
    return json.loads(path.read_text())


def prepare(root, scratch, base, arm, start, end):
    if not (0 <= start < end <= HORIZON and end in EVAL_STEPS):
        raise ValueError("Invalid training interval")
    cfg = recipe(arm)
    dest, local = root / arm, scratch / arm
    config = dest / "recipe.json"
    if start == 0:
        dest.mkdir()
        local.mkdir(parents=True)
        (local / "base_model").symlink_to(base, target_is_directory=True)
        write_json(local / "run.json", manifest(cfg))
        write_json(dest / "run.json", manifest(cfg))
        write_json(config, dict(envs=dict(kk=cfg)))
    elif not local.exists():
        # A new node may have no scratch after maintenance. Restore an exact
        # native state, including optimizer, scheduler and all four RNGs.
        archive = dest / f"archive-{start}"
        prior = checkpoint(archive, start)
        if read(archive / "run.json") != manifest(cfg):
            raise ValueError("Archive does not match the clean recipe")
        local.mkdir(parents=True)
        (local / "base_model").symlink_to(base, target_is_directory=True)
        shutil.copyfile(archive / "run.json", local / "run.json")
        shutil.copytree(prior, local / "resume" / prior.name)
        for name, digest in read(archive / "hashes.json").items():
            if sha256_file(local / "resume" / prior.name / name) != digest:
                raise ValueError(f"Restore failed for {name}")
    if (
        load_config(config, "kk") != cfg
        or read(dest / "run.json") != manifest(cfg)
        or read(local / "run.json") != manifest(cfg)
        or not (local / "base_model").samefile(base)
    ):
        raise ValueError("Changed run identity")
    if start:
        checkpoint(local, start)
    tag = f"{start}-{end}-{os.environ.get('SLURM_JOB_ID', 'local')}"
    spec = dict(
        size="4b",
        output=str(local),
        config=str(config),
        start=start,
        end=end,
        horizon=HORIZON,
        share=True,
        gram=8192,
        master=2048,
        batch=2,
        prompts=str(root / "prompts.tsv"),
        timing=str(dest / f"timing-{tag}.jsonl"),
        optimizer="adamw" if arm == "adamw" else "input-aware-muon",
    )
    path = dest / f"spec-{tag}.json"
    with path.open("x") as f:
        json.dump(spec, f, indent=2)
    return path


def train(root, scratch, base, arm, start, end):
    spec = prepare(root, scratch, base, arm, start, end)
    before = time.monotonic()
    launch(spec)
    elapsed = time.monotonic() - before
    dest, local = root / arm, scratch / arm
    native = checkpoint(local, end)
    history = read(native / "trainer_state.json")["log_history"]
    timing = [json.loads(line) for line in Path(read(spec)["timing"]).read_text().splitlines()]
    if [r["step"] for r in timing] != list(range(start + 1, end + 1)):
        raise ValueError("Incomplete training interval")
    for r, h in zip(timing, history[start:], strict=True):
        if (
            r["step"] != h["step"]
            or r["learning_rate"] != 1e-6
            or not 0 <= r["reward"] <= 1
            or r["reward"] * 256 != round(r["reward"] * 256)
            or r["refresh"] != (arm == "iam" and (r["step"] - 1) % 16 == 0)
        ):
            raise ValueError(f"Invalid update {r}")
    shutil.copyfile(native / "trainer_state.json", dest / f"state-{end}.json")
    hashes = {
        str(step): sha256_file(local / f"trajectory/global_step_{step}/model.safetensors")
        for step in EVAL_STEPS
        if start < step <= end
    }
    if hashes[str(end)] != sha256_file(native / "model.safetensors"):
        raise ValueError("Native weights and evaluation export disagree")
    write_json(dest / f"trained-{end}.json", dict(spec=spec.name, seconds=elapsed, weights=hashes))


def evaluate(root, scratch, base, arm, start, end):
    cfg = recipe(arm)
    cfg["model"].update(id=str(base), revision=None)
    config = root / arm / "eval.json"
    write_json(config, dict(envs=dict(kk=cfg)))
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3").split(",")
    if len(devices) != 4 or len(set(devices)) != 4:
        raise ValueError("Two disjoint TP2 groups required")
    weights = read(root / arm / f"trained-{end}.json")["weights"]
    steps = [step for step in EVAL_STEPS if start < step <= end]
    if not start and arm == "iam":
        steps.append(0)

    def score(group):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(devices[2 * group : 2 * group + 2]))
        for step in steps[group::2]:
            model = scratch / arm / f"trajectory/global_step_{step}" if step else base
            out = root / (arm if step else "base") / f"raw-{step}"
            cmd = [
                sys.executable,
                "-m",
                "relex_replication.evaluate",
                "--env",
                "kk",
                "--config",
                str(config),
                "--disable-vllm-custom-all-reduce",
                "--model",
                str(model),
                "--output",
                str(out),
            ]
            subprocess.run(cmd, env=env, check=True)
            identity = read(out / "evaluation.json")["model"]
            if read(out / "summary.json")["questions"] != 498 or identity["path"] != str(model.resolve()):
                raise ValueError(f"Wrong evaluation at {step}")
            if step and identity["files"]["model.safetensors"] != weights[str(step)]:
                raise ValueError(f"Wrong policy at {step}")

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(score, (0, 1)))


def archive(root, scratch, secondary, arm, step):
    """Use separate volumes for weights and optimizer moments, reserving space for both 8B jobs."""
    native = checkpoint(scratch / arm, step)
    dest = root / arm / f"archive-{step}"
    secondary.mkdir(parents=True, exist_ok=True)
    files = [p for p in native.iterdir() if p.is_file()]
    if len(files) != len(list(native.iterdir())):
        raise ValueError("Unexpected checkpoint layout")
    for volume, reserve, size in (
        (root, 130, sum(p.stat().st_size for p in files if p.name != "optimizer.pt")),
        (secondary, 79, (native / "optimizer.pt").stat().st_size),
    ):
        if shutil.disk_usage(volume).free < reserve * 2**30 + size:
            print("Archive deferred due to storage reserve. Keep", native, flush=True)
            return False
    target = dest / "resume" / native.name
    target.mkdir(parents=True)
    shutil.copyfile(root / arm / "run.json", dest / "run.json")
    hashes = {}
    for src in files:
        path = target / src.name
        if src.name == "optimizer.pt":
            external = secondary / f"{arm}-{step}-optimizer.pt"
            if external.exists():
                raise FileExistsError(external)
            path.symlink_to(external)
        digest = sha256_file(src)
        shutil.copyfile(src, path)
        if sha256_file(path) != digest:
            raise ValueError(f"Archive failed for {src}")
        hashes[src.name] = digest
    checkpoint(dest, step)
    write_json(dest / "hashes.json", hashes)
    return True


def main():
    parser = argparse.ArgumentParser()
    for name in ("root", "scratch", "base", "secondary"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--ends", type=int, nargs="+", default=[75, 250])
    parser.add_argument("--action", choices=("run", "score", "archive"), default="run")
    args = parser.parse_args()
    root, scratch, base = args.root.resolve(), args.scratch.resolve(), args.base.resolve(strict=True)
    scratch.mkdir(parents=True, exist_ok=True)
    if (root / "prompts.tsv").read_text() != prompt_plan(base):
        raise ValueError("Run does not match the frozen ordering or prompt tokens")
    if args.action == "run" and shutil.disk_usage(scratch).free < 300 * 2**30:
        raise ValueError("Need space for checkpoints and exports")
    start = args.start
    deferred = []
    for end in args.ends:
        for arm in args.arms:
            print(arm, start, end, flush=True)
            if args.action == "run":
                train(root, scratch, base, arm, start, end)
            save = args.action == "archive" or (args.action == "run" and end == args.ends[-1])
            if save and not archive(root, scratch, args.secondary.resolve(), arm, end):
                deferred.append((arm, end))
            if args.action != "archive":
                evaluate(root, scratch, base, arm, start, end)
        start = end
    if deferred:
        raise RuntimeError(f"Scored, but still need to archive {deferred}")


if __name__ == "__main__":
    main()
