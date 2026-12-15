"""Extend a finished four-rank IAM trajectory in a separate directory, retaining the parent state."""

import argparse
import errno
import json
import os
import shutil
from pathlib import Path

from experiments.iam_extension.run import branch_recipe, checkpoint, launch, manifest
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


def prepare(parent, dest, size, end, *, chunk=None, restart=None, resume_dir=None, trajectory_dir=None):
    src = parent / "long"
    source = json.loads((src / "run.json").read_text())
    cfg = source["config"]
    train = cfg["training"]
    grpo = train["grpo"]
    opts = train["input_aware_muon"]
    start = grpo["max_steps"]
    if start < 1000 or start % 100 or end <= start or end % 100:
        raise ValueError("Expected a longer horizon at a 100-update boundary")
    placement = dict(
        share=opts.get("share_metrics", False),
        gram=opts.get("gpu_gram_budget_mb", 0),
        master=opts.get("gpu_master_budget_mb", 0),
        batch=grpo["per_device_train_batch_size"],
    )
    expected = branch_recipe(size, **placement)
    previous = expected["training"]
    previous["grpo"]["max_steps"] = start
    previous["snapshot_steps"] = train["snapshot_steps"]
    if "gram_chunk" in opts:
        previous["input_aware_muon"]["gram_chunk"] = opts["gram_chunk"]
    if source != manifest(expected) or grpo["lr_scheduler_type"] != "constant":
        raise ValueError("Unexpected parent training recipe")
    if chunk is None:
        chunk = opts.get("gram_chunk", 1)
    if type(chunk) is not int or chunk < 1:
        raise ValueError("Invalid Gram chunk size")
    prior = checkpoint(src, start)
    grpo["max_steps"] = end
    train["snapshot_steps"] = ",".join(str(s) for s in range(start + 100, end + 1, 100))
    opts.pop("gram_chunk", None)
    if chunk > 1:
        opts["gram_chunk"] = chunk
    out = dest / "long"
    identity = dict(parent=str(src.resolve()), start=start, end=end, recipe=manifest(cfg))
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
    recipe = out / "recipe.json"
    if load_config(recipe, "kk") != cfg or json.loads((out / "run.json").read_text()) != manifest(cfg):
        raise ValueError("Unexpected continuation recipe")
    spec = dict(
        size=size,
        output=str(out),
        config=str(recipe),
        start=start,
        end=end,
        horizon=end,
        gram_chunk=chunk,
        timing=str(out / f"timing-{start}.jsonl"),
        **placement,
    )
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
    )
    launch(path)
    checkpoint(dest / "long", args.end)
    steps = json.loads((dest / "long/run.json").read_text())["config"]["training"]["snapshot_steps"]
    evaluate(dest, args.size, steps=steps.split(","))


if __name__ == "__main__":
    main()
