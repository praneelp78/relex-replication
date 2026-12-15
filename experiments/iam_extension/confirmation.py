"""Reproduce the reserved 8B comparison and run one arm from the pinned base."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from transformers import AutoTokenizer

from experiments.iam_extension.clock import UpdateClock
from experiments.iam_extension.compare import weight_digest
from experiments.iam_extension.repair import SAMPLES, canonical, plan, verify_history
from experiments.iam_extension.repair_readout import BASE_WEIGHTS, PLAN
from experiments.iam_extension.repair_worker import Probe
from experiments.iam_extension.run import branch_recipe, manifest
from experiments.iam_extension.sweep import write_json
from relex_replication import train
from relex_replication.data import load_config, sha256_file
from relex_replication.envs import KnightsKnaves

ARMS = {"iam": 0.0, "iam-m90": 0.9}
PROMPTS = 32
STEPS = 100
CHECKPOINTS = {32: "trajectory/global_step_32", 100: "resume/checkpoint-100"}
FROZEN = {
    "plan": "9e3a7419f8f650b9835be00bb024df26a98476ea6d687e7c74eccb7846f46bfc",
    "iam": "94cfa38910d4c4f1d0091b2184038a1ed69eb8816e3d07f26066a627cb1a9be6",
    "iam-m90": "187575d1c9fcdbcd074ce12f767f989f1be317b4c4dd4fdaff38812533fab2a1",
    "eval": "85d72b8c90d180a047aeb6c5457b51631a770cf6894b517964a599d2d43a4358",
}


def read(path):
    return json.loads(path.read_text())


def design(base):
    """Only the training split is used. Reserve puzzles unused in either part of the first screen."""
    screen = plan(base)
    env = KnightsKnaves()
    original = branch_recipe("8b", True, 0, 0, 1)
    rows = env.rows(original, "train")
    keys = {r["question_id"]: canonical(r) for r in rows}
    frequency = Counter(keys.values())
    seen = set(screen["training"] + screen["dev"])
    fresh = []
    for size in range(3, 8):
        candidates = [q for q, k in keys.items() if q.startswith(f"{size}ppl/") and q not in seen and frequency[k] == 1]
        fresh.extend(sorted(candidates, key=lambda q: hashlib.sha256(("confirm-100/" + q).encode()).digest())[:180])
    if len(set(fresh)) != 900 or seen.intersection(fresh):
        raise ValueError("Invalid confirmation split")
    excluded = set(fresh + screen["dev"])
    fit = [r for r in rows if r["question_id"] not in excluded]
    order = torch.randperm(len(fit), generator=torch.Generator().manual_seed(1)).tolist()[: PROMPTS * STEPS]
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    tokens = tokenizer([fit[i]["prompt"] for i in order], add_special_tokens=False)["input_ids"]
    totals = [sum(map(len, tokens[i : i + PROMPTS])) * SAMPLES for i in range(0, len(order), PROMPTS)]
    return dict(
        parent_plan=PLAN,
        base_weights=BASE_WEIGHTS,
        tokenizer=screen["tokenizer"],
        revision=screen["revision"],
        training=[fit[i]["question_id"] for i in order],
        prompt_tokens=totals,
        screen_dev=screen["dev"],
        evaluation=fresh,
        samples_per_prompt=SAMPLES,
        steps=STEPS,
        secondary_step=32,
        primary_step=STEPS,
        primary="paired accuracy difference in percentage points, iam-m90 minus iam, all 900",
        arms=list(ARMS),
    )


def recipe(receipt, name):
    cfg = branch_recipe("8b", True, 0, 0, 1)
    ids = receipt["evaluation"]
    if name != "eval":
        ids = receipt["screen_dev"] + ids
        settings = cfg["training"]
        settings.update(snapshot_steps="32", world_size=4)
        settings["grpo"].update(max_steps=STEPS, save_strategy="steps", save_steps=STEPS, save_only_model=True)
        if ARMS[name]:
            settings["input_aware_muon"]["momentum"] = ARMS[name]
    cfg["data"].update(dev_question_ids=ids, train_rows=4500 - len(ids), test_rows=len(ids))
    return cfg


def frozen(root):
    for key, expected in FROZEN.items():
        path = root / f"{key}.json"
        if sha256_file(path) != expected:
            raise ValueError(f"Changed design file {key}")
    receipt = read(root / "plan.json")
    for name in (*ARMS, "eval"):
        if load_config(root / f"{name}.json", "kk") != recipe(receipt, name):
            raise ValueError(f"Recipe mismatch for {name}")
    return receipt


def prepare(root, base):
    receipt = design(base)
    root.mkdir(parents=True, exist_ok=True)
    for key, expected in FROZEN.items():
        data = receipt if key == "plan" else dict(envs=dict(kk=recipe(receipt, key)))
        payload = (json.dumps(data, sort_keys=True, indent=2) + "\n").encode()
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f"Could not reproduce frozen {key}")
        path = root / f"{key}.json"
        if not path.exists():
            with path.open("xb") as stream:
                stream.write(payload)
    return frozen(root)


def policy_files(path):
    return {p.name: sha256_file(p) for p in sorted(path.iterdir()) if p.suffix in (".json", ".safetensors")}


def worker(root, name):
    receipt = frozen(root)
    dest = root / name
    args = [
        "--config",
        str(root / f"{name}.json"),
        "--env",
        "kk",
        "--output",
        str(dest),
        "--gradient-checkpointing",
        "--disable-vllm-custom-all-reduce",
        "--optimizer",
        "input-aware-muon",
        "--iam-share-metrics",
        "--iam-cpu-state",
        "--iam-momentum",
        str(ARMS[name]),
    ]
    clock = UpdateClock(dest / "timing.jsonl", 0, STEPS)
    probe = Probe(dest, receipt["prompt_tokens"], prompts=PROMPTS, ranks=4)
    train.main(args, callbacks=[clock, probe], local_base=True)


def verify_training(dest, receipt):
    cfg = recipe(receipt, dest.name)
    if read(dest / "run.json") != manifest(cfg):
        raise ValueError("Training identity changed")
    metrics = read(dest / "metrics.json")
    verify_history(metrics, receipt, prompts=PROMPTS, steps=STEPS)
    state = read(dest / CHECKPOINTS[STEPS] / "trainer_state.json")
    history = [r for r in state["log_history"] if "reward" in r]
    if state["global_step"] != STEPS or len(history) != STEPS:
        raise ValueError("Missing native training history")
    fields = (
        "step",
        "num_tokens",
        "completions/mean_length",
        "reward",
        "reward_std",
        "loss",
        "grad_norm",
        "learning_rate",
    )
    for row, logged in zip(metrics["log_history"], history, strict=True):
        if any(row[k] != logged.get(k) for k in fields):
            raise ValueError("Probe and trainer history differ")
    files = {str(step): policy_files(dest / subdir) for step, subdir in CHECKPOINTS.items()}
    for names in files.values():
        weight_digest(names)
    return files


def score(root, name, step, devices, files, *, model=None):
    if model is None:
        model = root / name / CHECKPOINTS[step]
    out = root / "dev" / name / f"raw-{step}"
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=",".join(devices),
        VLLM_USE_FLASHINFER_SAMPLER="0",
        NCCL_CONF_FILE=str(Path("experiments/engram/nccl.conf").resolve()),
    )
    start = time.monotonic()
    if not (out / "summary.json").exists():
        subprocess.run(
            [
                sys.executable,
                "-m",
                "relex_replication.evaluate",
                "--env",
                "kk",
                "--config",
                str(root / "eval-local.json"),
                "--model",
                str(model),
                "--output",
                str(out),
                "--disable-vllm-custom-all-reduce",
            ],
            env=env,
            check=True,
        )
        write_json(out / "duration.json", dict(seconds=time.monotonic() - start))
    identity = read(out / "evaluation.json")
    if (
        identity["model"] != {"path": str(model.resolve()), "files": files}
        or identity["config"] != load_config(root / "eval-local.json", "kk")
        or not identity.get("disable_custom_all_reduce")
        or read(out / "summary.json")["questions"] != 900
    ):
        raise ValueError("Scored a different checkpoint or question set")
    print(name, step, read(out / "summary.json"), flush=True)


def run(root, base, name):
    receipt = prepare(root, base)
    if weight_digest(policy_files(base)) != BASE_WEIGHTS:
        raise ValueError("Incorrect 8B base")
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3").split(",")
    if len(set(devices)) != 4 or len(devices) != 4 or torch.cuda.device_count() != 4:
        raise ValueError("Expected four visible GPUs")
    dest = root / name
    record = dest / "training.json"
    if not record.exists():
        dest.mkdir()
        (dest / "base_model").symlink_to(base, target_is_directory=True)
        write_json(dest / "run.json", manifest(recipe(receipt, name)))
        start = time.monotonic()
        subprocess.run(
            [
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
                "experiments.iam_extension.confirmation",
                "worker",
                str(root),
                name,
            ],
            check=True,
        )
        seconds = time.monotonic() - start
        files = verify_training(dest, receipt)
        write_json(record, dict(training_seconds=seconds, base=str(base), base_sha256=BASE_WEIGHTS, files=files))
    else:
        files = verify_training(dest, receipt)
        saved = read(record)
        if saved["files"] != files or saved["base"] != str(base) or saved["base_sha256"] != BASE_WEIGHTS:
            raise ValueError("Changed policy on evaluation retry")

    # Only the tokenizer path changes for offline scoring. Verify its source in the receipt.
    cfg = recipe(receipt, "eval")
    cfg["model"].update(id=str(base), revision=None)
    write_json(root / "eval-local.json", dict(envs=dict(kk=cfg)))
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(score, root, name, step, devices[2 * i : 2 * i + 2], files[str(step)])
            for i, step in enumerate(CHECKPOINTS)
        ]
        for task in futures:
            task.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run", "worker"])
    parser.add_argument("root", type=Path)
    parser.add_argument("arm", nargs="?", choices=list(ARMS))
    parser.add_argument("--base", type=Path)
    args = parser.parse_args()
    if args.action != "worker" and not args.base:
        parser.error("Provide a pinned local --base")
    if args.action != "prepare" and not args.arm:
        parser.error("Provide the training arm")
    if args.action == "prepare":
        prepare(args.root.resolve(), args.base.resolve())
    elif args.action == "worker":
        worker(args.root.resolve(), args.arm)
    else:
        run(args.root.resolve(), args.base.resolve(), args.arm)
