#!/usr/bin/env bash
# Four H100s per arm. Keep the source checkpoints outside Trainer's rotation tree.
set -euo pipefail
umask 077
test "$MODEL_SIZE" = 8b || test "$MODEL_SIZE" = 4b
parent="/shared/sky/$(id -un)"
root="$parent/relex-iam-extended-20261215"
cache=/tmp/relex-iam-extension-20261215
mkdir -p "$cache" "$root/logs" "$HOME/.cache/relex_replication"
exec 9>"$root/$MODEL_SIZE.lock"
flock -n 9
exec > >(tee -a "$root/logs/$MODEL_SIZE-${PHASE:-baseline}.log") 2>&1
date -u
hostname
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv
sha256sum relex_replication/{train,input_aware_muon}.py experiments/iam_extension/*.py
cp -rn "$parent/relex-kk-geometry-2004/public-data/." "$HOME/.cache/relex_replication/"
export UV_CACHE_DIR="$cache/uv" HF_HOME="$cache/hf"
export TORCHINDUCTOR_CACHE_DIR="$cache/$MODEL_SIZE/inductor" TRITON_CACHE_DIR="$cache/$MODEL_SIZE/triton"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONHASHSEED=1 VLLM_WORKER_MULTIPROC_METHOD=spawn TOKENIZERS_PARALLELISM=false
export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1
export CC="$parent/toolchain/env/bin/gcc" CXX="$parent/toolchain/env/bin/g++"
envdir="$cache/env-$(cat requirements{,-cpu}.txt | sha256sum | cut -c1-12)"
(
    flock -x 8
    if ! test -e "$envdir/.ready"; then
        "$parent/bin/uv" venv --allow-existing --python /shared/uvpy/cpython-3.12-linux-x86_64-gnu/bin/python3 "$envdir"
        "$parent/bin/uv" pip install --python "$envdir/bin/python" -r requirements.txt
        touch "$envdir/.ready"
    fi
) 8>"$cache/install.lock"
export CUDA_HOME="$envdir/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$envdir/bin:$CUDA_HOME/bin:$parent/toolchain/env/bin:$PATH"
python - <<'PY'
from importlib.metadata import version
import torch
from experiments.iam_extension.clock import peak_tflops
print({k: version(k) for k in ('torch','transformers','trl','vllm','accelerate')})
assert torch.cuda.device_count() == 4
for i in range(4):
    print(i, torch.cuda.get_device_name(i), peak_tflops(torch.cuda.get_device_name(i)))
PY
if [[ ${PHASE:-baseline} = baseline ]]; then
    python -m pytest -q tests/test_iam_distributed.py tests/test_input_aware_muon.py
    if [[ $MODEL_SIZE = 8b ]]; then
        (cd "$root/seed-8b" && sha256sum -c SHA256SUMS)
    elif ! test -e "$root/seed-4b/resume/checkpoint-10/trainer_state.json"; then
        python -m experiments.iam_extension.run "$root" 4b bootstrap
    fi
    python -m experiments.iam_extension.run "$root" "$MODEL_SIZE" baseline
elif [[ $PHASE = extend ]]; then
    # Keep the original rotation tree intact, even when resuming this extension.
    [[ ${END_STEP:?} =~ ^[1-9][0-9]*$ ]]
    parent_run="${PARENT_RUN:-$MODEL_SIZE}"
    [[ $parent_run = "$MODEL_SIZE" || $parent_run =~ ^${MODEL_SIZE}-[1-9][0-9]*$ ]]
    extra=()
    if [[ -n ${RESTART_STEP:-} ]]; then extra+=(--restart "$RESTART_STEP"); fi
    if [[ -n ${GRAM_CHUNK:-} ]]; then extra+=(--gram-chunk "$GRAM_CHUNK"); fi
    if [[ -n ${RESUME_DIR:-} ]]; then extra+=(--resume-dir "$RESUME_DIR"); fi
    if [[ -n ${TRAJECTORY_DIR:-} ]]; then extra+=(--trajectory-dir "$TRAJECTORY_DIR"); fi
    python -m experiments.iam_extension.continue_training "$MODEL_SIZE" "$root/$parent_run" \
        "$root/$MODEL_SIZE-$END_STEP" "$END_STEP" "${extra[@]}"
else
    python -m experiments.iam_extension.sweep "$root" "$MODEL_SIZE" "$PHASE"
fi
date -u
