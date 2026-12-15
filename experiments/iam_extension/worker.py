"""Launch a single isolated speed test or production branch under accelerate."""

import argparse
import json
from pathlib import Path

from experiments.iam_extension.clock import UpdateClock
from relex_replication import train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("spec", type=Path)
    spec = json.loads(parser.parse_args().spec.read_text())
    argv = [
        "--config",
        spec["config"],
        "--env",
        "kk",
        "--output",
        spec["output"],
        "--optimizer",
        "input-aware-muon",
        "--iam-cpu-state",
        "--disable-vllm-custom-all-reduce",
        "--stop-after",
        str(spec["end"]),
    ]
    if spec["size"] == "8b":
        argv.append("--gradient-checkpointing")
    if spec["start"]:
        argv.extend(["--resume", str(Path(spec["output"]) / "resume" / f"checkpoint-{spec['start']}")])
    else:
        argv.extend(["--extra-resume-step", "10"])
    if spec["share"]:
        argv.append("--iam-share-metrics")
    argv += ["--iam-gpu-gram-mb", str(spec["gram"]), "--iam-gpu-master-mb", str(spec["master"])]
    train.main(argv, callbacks=[UpdateClock(spec["timing"], spec["start"])], local_base=True)


if __name__ == "__main__":
    main()
