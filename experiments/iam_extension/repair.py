"""Controlled 8B GRPO screen for hidden step size and pre-polar momentum."""

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoTokenizer

from experiments.iam_extension.sweep import write_json
from experiments.knights_knaves_outcomes import positions
from relex_replication.data import CONFIGS, load_config, sha256_file
from relex_replication.envs import KnightsKnaves

STEPS = 32
PROMPTS = 8
SAMPLES = 8
DEV_PER_SIZE = 64
ARMS = {"adamw": None, "iam": (1, 0), "iam-x8": (8, 0), "iam-x8-m90": (8, 0.9), "iam-m90": (1, 0.9)}


def canonical(row):
    names, _ = positions(row)
    by_name = {name: f"@{i}" for i, name in enumerate(names)}
    return re.sub(r"\b[A-Za-z]+\b", lambda m: by_name.get(m[0], m[0]), row["prompt"])


def split(rows):
    # Keep only puzzles unique after replacing the names by introduction order in development.
    keys = {r["question_id"]: canonical(r) for r in rows}
    frequency = Counter(keys.values())
    chosen = []
    for people in range(3, 8):
        ids = [q for q, key in keys.items() if q.startswith(f"{people}ppl/") and frequency[key] == 1]
        chosen.extend(sorted(ids, key=lambda q: hashlib.sha256(q.encode()).digest())[:DEV_PER_SIZE])
    if len(chosen) != 5 * DEV_PER_SIZE or len(keys) != len(rows):
        raise ValueError("Expected 64 unique development puzzles per size")
    return chosen


def config(base, dev, name):
    cfg = load_config(CONFIGS / "qwen3_8b.json", "kk")
    cfg["data"].update(dev_question_ids=dev, train_rows=4500 - len(dev), test_rows=len(dev))
    # The local copy was verified against the pinned checkpoint and tokenizer.
    cfg["model"].update(id=str(base), revision=None)
    train = cfg["training"]
    batch = PROMPTS * SAMPLES
    train.update(world_size=2, completions_per_update=batch, snapshot_steps="0", trim_completion_padding=True)
    train["grpo"].update(
        max_steps=STEPS,
        generation_batch_size=batch,
        save_steps=STEPS,
        save_only_model=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    if name == "adamw":
        train["adamw_cpu_state"] = True
    elif name != "base":
        scale, momentum = ARMS[name]
        opts = dict(damping=0.001, refresh=16, cpu_state=True, share_metrics=True)
        if scale != 1:
            opts["hidden_lr_scale"] = scale
        if momentum:
            opts["momentum"] = momentum
        train["input_aware_muon"] = opts
    return cfg


def plan(base):
    env = KnightsKnaves()
    dev = split(env.rows(load_config(CONFIGS / "qwen3_8b.json", "kk"), "train"))
    cfg = config(base, dev, "base")
    fit = env.rows(cfg, "train")
    score = env.test_rows(cfg)
    if len(fit) != 4500 - len(dev) or {r["question_id"] for r in score} != set(dev):
        raise ValueError("Invalid split")
    if {r["prompt"] for r in fit} & {r["prompt"] for r in score}:
        raise ValueError("Overlapping training and development prompts")
    # Qwen's base tokenizer needs the Transformers pre-tokenizer configuration.
    # Encoding tokenizer.json directly produces different lengths on the pinned base.
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    order = torch.randperm(len(fit), generator=torch.Generator().manual_seed(1)).tolist()[: STEPS * PROMPTS]
    ids = [fit[i]["question_id"] for i in order]
    tokens = tok([fit[i]["prompt"] for i in order], add_special_tokens=False)["input_ids"]
    lengths = [len(ids) for ids in tokens]
    totals = [sum(lengths[j : j + PROMPTS]) * SAMPLES for j in range(0, len(order), PROMPTS)]
    return dict(
        dev=dev,
        training=ids,
        prompt_tokens=totals,
        steps=STEPS,
        arms=ARMS,
        tokenizer=sha256_file(base / "tokenizer.json"),
        revision="49e3418fbbbca6ecbdf9608b4d22e5a407081db4",
    )


def prepare(root, base):
    receipt = plan(base)
    for name in ["base", *ARMS]:
        cfg = config(base, receipt["dev"], name)
        # Config overrides have to follow the shared kk defaults.
        path = root / f"{name}.json"
        write_json(path, dict(envs=dict(kk=cfg)))
        if load_config(path, "kk") != cfg:
            raise ValueError(f"Recipe did not round trip for {name}")
    write_json(root / "plan.json", receipt)
    return receipt


def evaluate(root, name, model):
    out = root / "dev" / name
    subprocess.run(
        [
            sys.executable,
            "-m",
            "relex_replication.evaluate",
            "--env",
            "kk",
            "--config",
            str(root / f"{name}.json"),
            "--model",
            str(model),
            "--output",
            str(out),
            "--disable-vllm-custom-all-reduce",
        ],
        # Use the same sampler as the main evaluation grid. The FlashInfer JIT
        # cannot compile sampling with this cluster's installed CUDA headers.
        env=dict(os.environ, VLLM_USE_FLASHINFER_SAMPLER="0"),
        check=True,
    )
    res = json.loads((out / "summary.json").read_text())
    if res["questions"] != 5 * DEV_PER_SIZE:
        raise ValueError("Incomplete development evaluation")
    return res


def verify_history(state, receipt, *, prompts=PROMPTS, steps=STEPS):
    history = state["log_history"]
    if state["global_step"] != steps or len(history) != steps or len(receipt["prompt_tokens"]) != steps:
        raise ValueError("Unexpected horizon")
    prev = 0
    for i, r in enumerate(history):
        generated = r["completions/mean_length"] * prompts * SAMPLES
        if r["step"] != i + 1 or r["num_tokens"] - prev - generated != receipt["prompt_tokens"][i]:
            raise ValueError(f"Prompt totals differ at {i + 1}")
        if r["learning_rate"] != 1e-5 or not all(
            math.isfinite(r[k]) for k in ("loss", "grad_norm", "reward", "reward_std")
        ):
            raise ValueError(f"Invalid training metrics at {i + 1}")
        prev = r["num_tokens"]


def train_or_reuse(root, base, name, cfg, receipt):
    dest = root / name
    manifest = dict(config=cfg, env="kk", world_size=2)
    timing = dest / "training.json"
    if not timing.exists():
        start = time.monotonic()
        dest.mkdir()
        (dest / "base_model").symlink_to(base, target_is_directory=True)
        write_json(dest / "run.json", manifest)
        subprocess.run(
            [
                "accelerate",
                "launch",
                "--multi_gpu",
                "--main_process_port",
                "0",
                "--num_machines",
                "1",
                "--num_processes",
                "2",
                "--mixed_precision",
                "bf16",
                "--dynamo_backend",
                "no",
                "-m",
                "experiments.iam_extension.repair_worker",
                str(root),
                name,
            ],
            check=True,
        )
        elapsed = time.monotonic() - start
    else:
        elapsed = json.loads(timing.read_text())["training_seconds"]
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError("Invalid training time")
    if json.loads((dest / "run.json").read_text()) != manifest:
        raise ValueError("Training identity changed")
    verify_history(json.loads((dest / "metrics.json").read_text()), receipt)
    model = dest / "resume" / f"checkpoint-{STEPS}"
    state = json.loads((model / "trainer_state.json").read_text())
    if state["global_step"] != STEPS or not (model / "model.safetensors").stat().st_size:
        raise ValueError("Incomplete trained policy")
    if not timing.exists():
        write_json(timing, dict(training_seconds=elapsed))
    return model, elapsed


def run(root, base, names):
    root.mkdir(parents=True, exist_ok=True)
    if (root / "plan.json").exists():
        receipt = json.loads((root / "plan.json").read_text())
        if json.loads(json.dumps(plan(base))) != receipt:
            raise ValueError("Changed training plan")
    else:
        receipt = prepare(root, base)
    for name in names:
        cfg = config(base, receipt["dev"], name)
        if load_config(root / f"{name}.json", "kk") != cfg:
            raise ValueError("Changed recipe")
        if (root / f"{name}-result.json").exists():
            raise FileExistsError(f"Arm {name} already completed")
        model, elapsed = base, 0.0
        if name != "base":
            model, elapsed = train_or_reuse(root, base, name, cfg, receipt)
        start = time.monotonic()
        print("Scoring", name, "after", elapsed, "seconds", flush=True)
        result = evaluate(root, name, model)
        write_json(
            root / f"{name}-result.json",
            dict(
                name=name,
                training_seconds=elapsed,
                summary=result,
                evaluation_seconds=time.monotonic() - start,
            ),
        )
        print("Complete", name, result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("arms", nargs="+", choices=["base", *ARMS])
    args = parser.parse_args()
    run(args.root.resolve(), args.base.resolve(), args.arms)
