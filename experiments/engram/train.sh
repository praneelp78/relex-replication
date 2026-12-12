#!/usr/bin/env bash
# Run from the fork root. Node B has the scratch capacity for the dense trajectory.
set -euo pipefail
root=/tmp/relex-iam-praneel-20261207
shared="/shared/sky/$(id -un)"
evidence="$shared/relex-iam-20261207"
tag="$MODEL_SIZE-$RELEX_ENV-$OPTIMIZER"
run="$root/results/$tag"
mkdir -p "$root" "$evidence" "$HOME/.cache/relex_replication"
if [ -d "$evidence/public-data" ]; then
  cp -rn "$evidence/public-data/." "$HOME/.cache/relex_replication/"
elif [ "$RELEX_ENV" = math ] && [ -d "$evidence/math-data" ]; then
  cp -rn "$evidence/math-data/." "$HOME/.cache/relex_replication/"
fi
export PATH="$root/env/bin:$shared/toolchain/env/bin:$PATH"
export CC="$shared/toolchain/env/bin/gcc" CXX="$shared/toolchain/env/bin/g++"
export UV_CACHE_DIR="$root/cache/uv" HF_HOME="$root/cache/hf"
export TORCHINDUCTOR_CACHE_DIR="$root/cache/inductor" TRITON_CACHE_DIR="$root/cache/triton"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONHASHSEED=1 VLLM_WORKER_MULTIPROC_METHOD=spawn TOKENIZERS_PARALLELISM=false
if [ ! -x "$root/env/bin/accelerate" ]; then
  "$shared/bin/uv" venv --allow-existing --python /shared/uvpy/cpython-3.12-linux-x86_64-gnu/bin/python3 "$root/env"
  "$shared/bin/uv" pip install --python "$root/env/bin/python" -r requirements.txt
fi
export CUDA_HOME="$root/env/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
# Use host transport on Slinky. Direct GPU collectives can hang at the first
# reduction, and colocated vLLM otherwise bypasses the NCCL transport settings.
export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1
options=(--disable-vllm-custom-all-reduce)
if [ "$MODEL_SIZE" = 8b ]; then
  options+=(--gradient-checkpointing)
fi
config="configs/qwen3_$MODEL_SIZE.json"
if [ "$MODEL_SIZE" = 1.5b ]; then
  config=configs/qwen25_math_1.5b.json
elif [ "$OPTIMIZER" = input-aware-muon ]; then
  options+=(--iam-cpu-state)
fi
# This trainer's resume checkpoints are distinct from its model-only snapshots.
for candidate in $(ls -d "$run"/resume/checkpoint-* 2>/dev/null | sort -Vr); do
  if [ -s "$candidate/trainer_state.json" ] && [ -s "$candidate/optimizer.pt" ]; then
    options+=(--resume "$candidate")
    break
  fi
done
if ! [ -s "$run/resume/checkpoint-500/trainer_state.json" ]; then
  if [ "$MODEL_SIZE" = 8b ] && [ "$OPTIMIZER" = adamw ]; then
    python -m experiments.engram.check_adamw
    options+=(--adamw-cpu-state)
  fi
  ranks=$(python -c "import torch; print(torch.cuda.device_count())")
  accelerate launch --multi_gpu --main_process_port 0 --num_machines 1 --num_processes "$ranks" --mixed_precision bf16 --dynamo_backend no \
    -m relex_replication.train --config "$config" --env "$RELEX_ENV" --optimizer "$OPTIMIZER" \
    --output "$run" "${options[@]}" 2>&1 | tee -a "$evidence/$tag.log"
fi
if [ "${RUN_GRID:-1}" = 1 ]; then
  export VLLM_USE_FLASHINFER_SAMPLER=0
  python -m experiments.engram.evaluate --run "$run" --size "$MODEL_SIZE" --env "$RELEX_ENV" \
    --output "$evidence/evals/$OPTIMIZER/$MODEL_SIZE-$RELEX_ENV" 2>&1 | tee -a "$evidence/$tag-eval.log"
  if [ "${COMPACT_AFTER_GRID:-0}" = 1 ]; then
    python -m experiments.engram.archive compact --run "$run"
  fi
fi
