"""Launch a single isolated speed test or production branch under accelerate."""

import argparse
import csv
import json
from pathlib import Path

from experiments.iam_extension.clock import UpdateClock
from relex_replication import train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("spec", type=Path)
    spec = json.loads(parser.parse_args().spec.read_text())
    optimizer = spec.get("optimizer", "input-aware-muon")
    adamw = optimizer == "adamw"
    argv = [
        "--config",
        spec["config"],
        "--env",
        "kk",
        "--output",
        spec["output"],
        "--optimizer",
        optimizer,
        "--adamw-cpu-state" if adamw else "--iam-cpu-state",
        "--disable-vllm-custom-all-reduce",
        "--stop-after",
        str(spec["end"]),
    ]
    if spec["size"] == "8b":
        argv.append("--gradient-checkpointing")
    if spec["start"]:
        argv.extend(["--resume", str(Path(spec["output"]) / "resume" / f"checkpoint-{spec['start']}")])
    elif spec["size"] == "4b":
        argv.extend(["--extra-resume-step", "10"])
    if not adamw:
        if spec["share"]:
            argv.append("--iam-share-metrics")
        argv += ["--iam-gpu-gram-mb", str(spec["gram"]), "--iam-gpu-master-mb", str(spec["master"])]
        argv += ["--iam-gram-chunk", str(spec.get("gram_chunk", 1))]
    prompts = None
    if "prompts" in spec:
        with Path(spec["prompts"]).open() as stream:
            prompts = {int(r["step"]): int(r["prompt_tokens"]) for r in csv.DictReader(stream, delimiter="\t")}
        if not all(i in prompts for i in range(spec["start"] + 1, spec["end"] + 1)):
            raise ValueError("Missing expected prompt counts")
    clock = UpdateClock(spec["timing"], spec["start"], spec.get("horizon", 1000), adamw=adamw, prompts=prompts)
    train.main(argv, callbacks=[clock], local_base=True)


if __name__ == "__main__":
    main()
