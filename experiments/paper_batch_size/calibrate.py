"""Run the authors' four Figure 4 grids and persist metrics without a W&B account."""
import argparse
import fcntl
import itertools
import json
import math
import os
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

UPSTREAM_REVISION = "3558304a0a3e97c616ec3dfedae155fb6b937ba7"
TRAIN_TOKENS = 598_310_400
AXES = {"lr": "+overwrite.opt.peak_lr", "b1": "opt.b1", "b2": "opt.b2", "t2": "+overwrite.opt.t2"}


def trials(upstream):
    grid = []
    for axis, parameter in AXES.items():
        path = upstream / f"runs/lm30m/hparam_scaling/lm30m_adam_{axis}.yaml"
        spec = yaml.safe_load(path.read_text())
        fixed = [v for v in spec["command"] if v.startswith(("+", "opt."))]
        params = spec["parameters"]
        for seed, batch, (index, value) in itertools.product(
            params["seed"]["values"], params["opt.batch_size"]["values"], enumerate(params[parameter]["values"])
        ):
            grid.append(dict(id=f"{axis}-b{batch}-v{index}-s{seed}", axis=axis, batch=batch, seed=seed,
                             index=index, value=value, args=[*fixed, f"seed={seed}", f"opt.batch_size={batch}",
                                                            f"{parameter}={value}"]))
    # Breadth first, so the first seed covers three values per axis and batch before replication.
    anchors = (6, 3, 9)
    batches = (64, 16, 256, 4, 1024, 1, 4096)
    return sorted(grid, key=lambda c: (c["seed"], c["index"] not in anchors,
                                       anchors.index(c["index"]) if c["index"] in anchors else c["index"],
                                       batches.index(c["batch"]), list(AXES).index(c["axis"])))


def write_json(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w") as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, allow_nan=False)
            stream.write("\n")
            stream.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def check_manifest(root, cells):
    path = root / "manifest.json"
    expected = {"upstream": UPSTREAM_REVISION, "trials": cells}
    with (root / "manifest.lock").open("a") as lock:
        fcntl.lockf(lock, fcntl.LOCK_EX)
        if path.exists():
            if json.loads(path.read_text()) != expected:
                raise ValueError(f"Existing sweep differs from requested grid: {path}")
        else:
            write_json(path, expected)


class LocalMetrics:
    """The four W&B methods the official trainer uses, with a local JSONL sink."""

    def __init__(self, output):
        self.output = output
        self.summary = {}
        self.final_step = None
        self.eval_loss = None

    def init(self, *, config, **kwargs):
        write_json(self.output / "config.json", config)
        (self.output / "history.jsonl").write_text("")

    def log(self, metrics, step):
        numeric = {k: float(v) for k, v in metrics.items()}
        row = {k: v if math.isfinite(v) else None for k, v in numeric.items()}
        with (self.output / "history.jsonl").open("a") as stream:
            stream.write(json.dumps({"step": step + 1, **row}, allow_nan=False) + "\n")
        if "eval_loss" in row:
            self.final_step = step + 1
            self.eval_loss = row["eval_loss"]

    def finish(self):
        pass


def run_one(upstream, args, output, expected_steps):
    # Import only inside the trial so the coordinator never initializes CUDA.
    sys.path.insert(0, str(upstream))
    import hydra
    import main as paper
    import train

    output.mkdir(parents=True, exist_ok=True)
    metrics = LocalMetrics(output)
    train.wandb = metrics
    with hydra.initialize_config_dir(version_base=None, config_dir=str(upstream / "configs")):
        config = hydra.compose(config_name="base", overrides=args)
    paper.main.__wrapped__(config)
    if metrics.final_step != expected_steps:
        raise RuntimeError(f"Expected evaluation after {expected_steps} steps, got {metrics.final_step}")
    write_json(output / "result.json", dict(steps=metrics.final_step, eval_loss=metrics.eval_loss,
               status="diverged" if metrics.eval_loss is None else "complete", upstream=UPSTREAM_REVISION))


def run_cell(source, cell, dataset, root, *, skip_busy):
    dest = root / "trials" / cell["id"]
    dest.mkdir(parents=True, exist_ok=True)
    # POSIX record locks interoperate between the local ext4 and NFS mounts.
    # The training process owns the lock until its terminal result is on disk.
    # If it dies, another worker can replay the trial from the original seed.
    with (dest / "trial.lock").open("a") as lock:
        try:
            fcntl.lockf(lock, fcntl.LOCK_EX | (fcntl.LOCK_NB if skip_busy else 0))
        except BlockingIOError:
            return
        if not (dest / "result.json").is_file():
            run_one(source, [*cell["args"], dataset], dest, TRAIN_TOKENS // (512 * cell["batch"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("manifest", "worker", "trial", "smoke"))
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--trial")
    parser.add_argument("--skip-busy", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--first-seed", type=int, choices=range(5), help="Visit this seed first; preserves the grid.")
    opt = parser.parse_args()
    source = opt.upstream.resolve()
    root = opt.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    cells = trials(source)
    if len(cells) != 1820 or len({c["id"] for c in cells}) != len(cells):
        raise ValueError("Figure 4 sweep definitions changed")
    if opt.mode == "manifest":
        check_manifest(root, cells)
        return
    if not opt.dataset or not opt.dataset.is_file():
        raise FileNotFoundError(opt.dataset)
    dataset = f"ds_path={opt.dataset.resolve()}"
    if opt.mode == "smoke":
        # Exercise the real optimizer, gradient accumulation and evaluation outside the suite.
        args = ["+hparams=lm11m_fwedu_adam", "opt.batch_size=4", "opt.max_microbatch_size=2",
                "model.D=64", "model.H=32", "model.L=1", "model.T=32", "num_tokens_train=4096",
                "num_tokens_valid=1024", "log_every_tokens=512", dataset]
        run_one(source, args, root / "smoke", 32)
        return
    if opt.mode == "trial":
        cell = next(c for c in cells if c["id"] == opt.trial)
        run_cell(source, cell, dataset, root, skip_busy=opt.skip_busy)
        return
    check_manifest(root, cells)
    retire = root / f".retire-{socket.gethostname()}-{os.getpid()}"
    print(f"To finish after the current trial, create {retire}", flush=True)
    if opt.first_seed is not None:
        cells = sorted(cells, key=lambda cell: cell["seed"] != opt.first_seed)
    for cell in cells:
        dest = root / "trials" / cell["id"]
        if (dest / "result.json").is_file():
            continue
        if retire.exists():
            retire.unlink()
            print("Worker retired at a trial boundary", flush=True)
            return
        dest.mkdir(parents=True, exist_ok=True)
        print(f"Training {cell['id']}", flush=True)
        with (dest / "process.log").open("a") as log:
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "trial", "--skip-busy", "--trial", cell["id"],
                            "--upstream", str(source), "--dataset", str(opt.dataset.resolve()),
                            "--output", str(root)], stdout=log, stderr=subprocess.STDOUT, check=True)
    if all((root / "trials" / cell["id"] / "result.json").is_file() for cell in cells):
        write_json(root / "finished.json", {"trials": len(cells), "upstream": UPSTREAM_REVISION})


if __name__ == "__main__":
    main()
