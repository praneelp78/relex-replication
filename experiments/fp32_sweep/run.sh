#!/usr/bin/env bash
set -euo pipefail
shared=/shared/sky/$(id -un)
run=$shared/relex-fp32-muon-20261207
scratch=/tmp/relex-fp32-muon-20261207
other=/tmp/relex-iam-praneel-20261207
models=$scratch/models
results=$run/results
radii=(1.0 0.25 4.0)
materialize_options=()
if [[ ${ROUND_FIRST:-0} == 1 ]]; then
  models=$scratch/rounded-hidden-models
  results=$run/rounded-hidden
  radii=(1.0)
  materialize_options=(--round-first)
  test -s "$run/capture/capture.json"
fi
mkdir -p "$scratch" "$results" "$HOME/.cache/relex_replication"
cp -rn "$shared/relex-iam-20261207/math-data/." "$HOME/.cache/relex_replication/"
envdir=$other/env
if ! test -x "$envdir/bin/accelerate"; then
  envdir=$scratch/env
  export UV_CACHE_DIR="$scratch/uv" UV_HTTP_TIMEOUT=180
  "$shared/bin/uv" venv --allow-existing --python /shared/uvpy/cpython-3.12-linux-x86_64-gnu/bin/python3 "$envdir"
  "$shared/bin/uv" pip install --python "$envdir/bin/python" -r requirements.txt
fi
export CUDA_HOME="$envdir/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$envdir/bin:$CUDA_HOME/bin:$shared/toolchain/env/bin:$PATH"
export CC="$shared/toolchain/env/bin/gcc" CXX="$shared/toolchain/env/bin/g++"
export HF_HOME="$scratch/hf" TORCHINDUCTOR_CACHE_DIR="$scratch/inductor" TRITON_CACHE_DIR="$scratch/triton"
export VLLM_CACHE_ROOT="$scratch/vllm" FLASHINFER_WORKSPACE_BASE="$scratch/flashinfer" VLLM_USE_FLASHINFER_SAMPLER=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONHASHSEED=1 VLLM_WORKER_MULTIPROC_METHOD=spawn TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:-0,1}"
if [[ ${ROUND_FIRST:-0} != 1 && ${#devices[@]} != 2 ]]; then echo "The capture and FP32 sweep need two assigned GPUs" >&2; exit 1; fi
if ! test -s "$run/capture/capture.json"; then
  training=$(mktemp -d "$scratch/training-XXXXXX")
  accelerate launch --multi_gpu --main_process_port 0 --num_machines 1 --num_processes 2 --mixed_precision bf16 --dynamo_backend no \
    -m experiments.fp32_sweep.capture --capture "$run/capture" --config configs/qwen25_math_1.5b.json --env math \
    --optimizer input-aware-muon --stop-after 1 --output "$training" 2>&1 | tee "$run/first-step.log"
  cp "$training/run.json" "$run/training-recipe.json"
  # The prepared base and the run's actual base must have identical weights.
  (cd "$run/base"; sha256sum *.safetensors) > "$run/base.sha256"
  (cd "$training/base_model"; sha256sum -c "$run/base.sha256")
fi
rsync -a "$run/capture/" "$scratch/capture/"
rsync -a "$run/base/" "$scratch/base/"
if ! test -s "$scratch/directions/geometry.json"; then
  python -m experiments.fp32_sweep.directions --base "$scratch/base" --capture "$scratch/capture" --dest "$scratch/directions"
fi
cp "$scratch/directions/geometry.json" "$results/geometry.json"
arm_run() {
  local arm=$1
  export CUDA_VISIBLE_DEVICES=$2
  python -m experiments.fp32_sweep.materialize --arm "$arm" --base "$scratch/base" --capture "$scratch/capture" \
     --directions "$scratch/directions" --output "$models" "${materialize_options[@]}"
  cp "$models/$arm/distances.json" "$results/$arm-distances.json"
  for radius in "${radii[@]}"; do
    if ! test -s "$results/$arm/$radius/summary.json"; then
      python -m relex_replication.evaluate --env math --config configs/qwen25_math_1.5b.json \
        --model "$models/$arm/$radius" --output "$results/$arm/$radius"
    fi
    python -m experiments.fp32_sweep.compare --results "$results"
  done
}
if [[ ${ROUND_FIRST:-0} == 1 ]]; then
  for arm in muon input_aware_muon; do
    arm_run "$arm" "${devices[0]}" > "$results/$arm.log" 2>&1
  done
  exit 0
fi
arm_run muon "${devices[0]}" > "$run/muon.log" 2>&1 & plain=$!
arm_run input_aware_muon "${devices[1]}" > "$run/input_aware_muon.log" 2>&1 & aware=$!
status=0
wait "$plain" || status=$?
wait "$aware" || status=$?
if test "$status" != 0; then tail -30 "$run/muon.log" "$run/input_aware_muon.log"; exit "$status"; fi
python -m experiments.fp32_sweep.compare --results "$run/results" --require-all
