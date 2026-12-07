"""Match hidden-layer first-step output RMS to AdamW at its benchmark multiplier."""
import argparse
import json
from pathlib import Path

from relex_replication.extrapolate import build


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--metric", type=Path, required=True, help="output of experiments.first_step_metric")
    p.add_argument("--alpha", type=float, default=1000)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    metric = json.loads(args.metric.read_text())
    scale = args.alpha * metric["adamw_to_iam_rms_ratio"]
    hidden = {row["weight"]: scale for row in metric["layers"]}
    if not hidden or len(hidden) != metric["matrices"]:
        p.error("expected distinct hidden matrices in the training metric")
    build(args.run, args.output, alpha=args.alpha, tensor_alphas=hidden)
    print(f"Scaled {len(hidden)} matrix updates by {scale}; auxiliary updates use {args.alpha}.")


if __name__ == "__main__":
    main()
