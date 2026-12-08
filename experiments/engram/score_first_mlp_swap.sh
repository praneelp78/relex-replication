#!/usr/bin/env bash
# Invoke from the same pinned evaluation environment as the ordinary 1.5B MATH scores.
set -euo pipefail
audit=${1:?shared GRPO audit directory}
scratch=${2:?node-local model scratch directory}
builder=${3:?path to first_mlp_swap.py}
results="$audit/first-mlp-swap-200-300"
mkdir -p "$results" "$scratch"
exec 7>"$results/score.lock"
flock -n 7 || exit 0
for step in 200 300; do
  (cd "$audit/snapshots/iam/global_step_$step" && sha256sum --quiet --check SHA256SUMS)
done
for recipient in 200 300; do
  donor=300
  if [[ $recipient == 300 ]]; then donor=200; fi
  tag="rest-$recipient-first-mlp-$donor"
  out="$results/$tag"
  if test -s "$out/repairs.json"; then continue; fi
  model="$scratch/$tag"
  python "$builder" --recipient "$audit/snapshots/iam/global_step_$recipient" \
    --donor "$audit/snapshots/iam/global_step_$donor" --output "$model"
  python -m relex_replication.evaluate --model "$model" --output "$out"
  python -m relex_replication.analyze --base "$audit/../evals/shared/1.5b-math/base" --target "$out" --json "$out/repairs.json"
done
