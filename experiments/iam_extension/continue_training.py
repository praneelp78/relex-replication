"""Extend a finished four-rank trajectory in a separate directory, retaining the parent state."""

import argparse
import errno
import json
import os
import shutil
from pathlib import Path

from experiments.iam_extension.run import branch_recipe, checkpoint, launch, manifest, recipe
from experiments.iam_extension.sweep import evaluate
from relex_replication.data import load_config, sha256_file


def seed_file(source, target):
    """Keep parent files outside rotation, verifying any cross-volume copy."""
    try:
        os.link(source, target)
        return
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
    shutil.copyfile(source, target)
    if sha256_file(target) != sha256_file(source):
        raise ValueError(f"Checkpoint copy failed verification: {target}")


def prepare(parent, dest, size, end, *, chunk=None, restart=None, resume_dir=None, trajectory_dir=None,
            adamw=False, prompts=None):
    src = parent / "long"
    source = json.loads((src / "run.json").read_text())
    cfg = source["config"]
    train = cfg["training"]
    grpo = train["grpo"]
    opts = train.get("input_aware_muon", {})
    start = grpo["max_steps"]
    # Allow one ten-update follow-up while preserving the global 100-update scoring grid.
    if start < (500 if adamw else 1000) or end <= start or start % 100 not in (0, 10) or end % 100 not in (0, 10):
        raise ValueError("Expected a longer horizon on the scoring grid or ten updates later")
    placement = dict(
        share=opts.get("share_metrics", False),
        gram=opts.get("gpu_gram_budget_mb", 0),
        master=opts.get("gpu_master_budget_mb", 0),
        batch=grpo["per_device_train_batch_size"],
    )
    if adamw:
        if size != "8b" or chunk is not None or prompts is None:
            raise ValueError("8B AdamW requires planned prompt counts and no Gram options")
        expected = recipe(size)
        del expected["training"]["input_aware_muon"]
        expected["training"]["adamw_cpu_state"] = True
    else:
        expected = branch_recipe(size, **placement)
    previous = expected["training"]
    previous["grpo"]["max_steps"] = start
    previous["snapshot_steps"] = train["snapshot_steps"]
    if not adamw and "gram_chunk" in opts:
        previous["input_aware_muon"]["gram_chunk"] = opts["gram_chunk"]
    if source != manifest(expected) or grpo["lr_scheduler_type"] != "constant":
        raise ValueError("Unexpected parent training recipe")
    if chunk is None:
        chunk = opts.get("gram_chunk", 1)
    if type(chunk) is not int or chunk < 1:
        raise ValueError("Invalid Gram chunk size")
    prior = checkpoint(src, start)
    grpo["max_steps"] = end
    train["snapshot_steps"] = ",".join(map(str, [*range((start // 100 + 1) * 100, end, 100), end]))
    opts.pop("gram_chunk", None)
    if chunk > 1:
        opts["gram_chunk"] = chunk
    out = dest / "long"
    identity = dict(parent=str(src.resolve()), start=start, end=end, recipe=manifest(cfg))
    if prompts is not None:
        identity["prompts_sha256"] = sha256_file(prompts)
    locations = {"resume": resume_dir, "trajectory": trajectory_dir}
    external = {name: path.resolve() for name, path in locations.items() if path is not None}
    identity.update({name: str(path) for name, path in external.items()})
    if restart is None:
        base = (src / "base_model").resolve(strict=True)
        dest.mkdir(parents=True, exist_ok=False)
        out.mkdir()
        for name, target in external.items():
            target.mkdir(parents=True, exist_ok=False)
            (out / name).symlink_to(target, target_is_directory=True)
        (dest / "continuation.json").write_text(json.dumps(identity, indent=2) + "\n")
        (out / "run.json").write_text(json.dumps(manifest(cfg), indent=2) + "\n")
        (out / "base_model").symlink_to(base, target_is_directory=True)
        shutil.copytree(prior, out / "resume" / prior.name, copy_function=seed_file)
        (out / "recipe.json").write_text(json.dumps(dict(envs=dict(kk=cfg)), indent=2) + "\n")
    else:
        if not start < restart < end or json.loads((dest / "continuation.json").read_text()) != identity:
            raise ValueError("Different continuation recipe or invalid restart")
        for name in locations:
            path = out / name
            if path.resolve(strict=name in external) != external.get(name, out.resolve() / name):
                raise ValueError(f"Continuation changed its {name} directory")
        checkpoint(out, restart)
        start = restart
    config_path = out / "recipe.json"
    if load_config(config_path, "kk") != cfg or json.loads((out / "run.json").read_text()) != manifest(cfg):
        raise ValueError("Unexpected continuation recipe")
    spec = dict(
        size=size,
        output=str(out),
        config=str(config_path),
        start=start,
        end=end,
        horizon=end,
        gram_chunk=chunk,
        timing=str(out / f"timing-{start}.jsonl"),
        **placement,
    )
    if adamw:
        spec["optimizer"] = "adamw"
    if prompts is not None:
        spec["prompts"] = str(prompts.resolve())
    path = out / f"spec-{start}.json"
    with path.open("x") as f:
        json.dump(spec, f, indent=2)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", choices=["4b", "8b"])
    parser.add_argument("parent", type=Path, help="completed run directory containing long/")
    parser.add_argument("destination", type=Path, help="new run directory")
    parser.add_argument("end", type=int)
    parser.add_argument("--resume-dir", type=Path, help="new directory for rotating full checkpoints")
    parser.add_argument("--trajectory-dir", type=Path, help="new directory for model-only exports")
    parser.add_argument("--gram-chunk", type=int)
    parser.add_argument("--restart", type=int)
    parser.add_argument("--adamw", action="store_true", help="Continue the 8B host-state AdamW control")
    parser.add_argument("--prompts", type=Path, help="Expected prompt token counts per update")
    args = parser.parse_args()
    dest = args.destination.resolve()
    path = prepare(
        args.parent.resolve(),
        dest,
        args.size,
        args.end,
        chunk=args.gram_chunk,
        restart=args.restart,
        resume_dir=args.resume_dir,
        trajectory_dir=args.trajectory_dir,
        adamw=args.adamw,
        prompts=args.prompts,
    )
    launch(path)
    checkpoint(dest / "long", args.end)
    steps = json.loads((dest / "long/run.json").read_text())["config"]["training"]["snapshot_steps"]
    evaluate(dest, args.size, steps=steps.split(","))


if __name__ == "__main__":
    main()
