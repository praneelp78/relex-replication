"""Run the article's raw, extrapolated, and paired-repair evaluations on a saved trajectory."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def variants(size, env):
    yield "base", "base_model", []
    if size == "1.5b":
        raw = [2, 5, 10, 25, 50, 75, 500]
    elif size == "4b":
        raw = [75, 500]
    else:
        raw = [55, 100, 200, 300, 400, 500]
    for step in raw:
        yield f"raw-{step}", f"trajectory/global_step_{step}", []
    if size == "1.5b":
        yield "released", "relex-rlvr/RELEX-Qwen2.5-Math-1.5B", []
    if size != "8b":
        alphas = [1, 3, 10, 30, 100, 300, 500]
        if size == "1.5b":
            alphas += [0, 1000, 3000]
        for alpha in alphas:
            flags = [] if size == "1.5b" else ["--fp16-delta"]
            yield f"alpha-{alpha}", None, ["--alpha", str(alpha), *flags]
        prefixes = [2, 5, 10, 20, 50, 75]
        if size == "1.5b":
            prefixes.append(25)
        for k in sorted(prefixes):
            yield f"prefix-{k}", None, ["--prefix", str(k)]
        if size == "4b" and env != "math":
            for scale in [0.15, 0.3, 0.5, 0.75, 1.5]:
                yield f"scale-{scale}", None, ["--prefix", "75", "--lam", str(scale)]
    else:
        for horizon in [100, 200, 300, 400, 500]:
            yield f"horizon-{horizon}", None, ["--prefix", "55", "--target-step", str(horizon)]
        for scale in [0.05, 0.1, 0.15, 0.2, 0.3, 0.5]:
            yield f"scale-{scale}", None, ["--prefix", "55", "--lam", str(scale)]


def run(module, *args):
    subprocess.run([sys.executable, "-m", f"relex_replication.{module}", *map(str, args)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--size", choices=["1.5b", "4b", "8b"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--disable-vllm-custom-all-reduce", action="store_true")
    parser.add_argument("--only", nargs="+", help="evaluate a subset, e.g. base raw-500 alpha-1000")
    args = parser.parse_args()
    manifest = json.loads((args.run / "run.json").read_text())
    env = manifest["env"]
    configs = {"1.5b": "qwen25_math_1.5b", "4b": "qwen3_4b", "8b": "qwen3_8b"}
    config = Path(__file__).resolve().parents[1] / "configs" / (configs[args.size] + ".json")
    if json.loads(config.read_text())["model"] != manifest["config"]["model"]:
        raise ValueError("run model differs from the selected size")
    args.output.mkdir(parents=True, exist_ok=True)
    plan = list(variants(args.size, env))
    if args.only and set(args.only) - {v[0] for v in plan}:
        raise ValueError("unknown grid variant")
    for name, saved, build in plan:
        if args.only and name not in args.only:
            continue
        out = args.output / name
        # Stable model path preserves upstream model fingerprints for evaluation resumes.
        if saved is None:
            scratch = args.run / "grid-models"
            scratch.mkdir(exist_ok=True)
            model = scratch / name
            with tempfile.TemporaryDirectory(dir=scratch) as temp:
                if not model.exists():
                    building = Path(temp) / "model"
                    run("extrapolate", "--run", args.run, "--output", building, *build)
                    building.rename(model)
        else:
            model = saved if name == "released" else args.run / saved
        extra = ["--revision", "458878c19dd5abbdbf89de91f7267ad249fca00a"] if name == "released" else []
        if args.disable_vllm_custom_all_reduce:
            extra.append("--disable-vllm-custom-all-reduce")
        run("evaluate", "--model", model, "--env", env, "--config", config, "--output", out, *extra)
        if name != "base" and (args.output / "base/summary.json").exists():
            run("analyze", "--base", args.output / "base", "--target", out, "--json", out / "repairs.json")
        if saved is None:
            # These weights are derived from the retained trajectory, and can be rebuilt.
            import shutil

            shutil.rmtree(model)


if __name__ == "__main__":
    main()
