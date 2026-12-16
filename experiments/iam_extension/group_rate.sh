#!/usr/bin/env bash
# Start an independent fixed-budget pair, leaving all long-run state untouched.
set -euo pipefail
umask 077
root=${1:?shared screen root}
cell=${2:?G and LR}
shift 2
shared=/shared/sky/$(id -un)
seed="$shared/relex-iam-extended-20261215/seed-8b"
cache=/tmp/relex-iam-confirmation-20261215
scratch="/tmp/kk-grpo-group-rate"
mkdir -p "$root/logs" "$cache" "$HOME/.cache/relex_replication"
exec 9>"$root/$cell.lock"
flock -n 9
exec > >(tee "$root/logs/$cell-$SLURM_JOB_ID-${SLURM_STEP_ID:-main}.log") 2>&1
date -u
hostname
df -h /tmp "$root"
cp -rn "$shared/relex-kk-geometry-2004/public-data/." "$HOME/.cache/relex_replication/"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=1 VLLM_WORKER_MULTIPROC_METHOD=spawn TOKENIZERS_PARALLELISM=false
export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 HF_HUB_OFFLINE=1 HF_HOME="$cache/hf"
export TORCHINDUCTOR_CACHE_DIR="$cache/inductor" TRITON_CACHE_DIR="$cache/triton"
export CC="$shared/toolchain/env/bin/gcc" CXX="$shared/toolchain/env/bin/g++"
envdir=/tmp/relex-iam-extension-20261215/env-$(cat requirements{,-cpu}.txt | sha256sum | cut -c1-12)
if ! test -f "$envdir/.ready"; then
    envdir=/tmp/relex-iam-restart-20261215/env
fi
test -x "$envdir/bin/python"
export CUDA_HOME="$envdir/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$envdir/bin:$shared/toolchain/env/bin:$PATH"
(
    cd "$seed"
    echo 'ee1b59550a8d1fae8fc3e929f2bf4402a8d0812603fcd3d8d89a85b97f3edf08  SHA256SUMS' | sha256sum -c -
    grep '  base_model/' SHA256SUMS | sha256sum -c -
)
python -m pytest -q tests/test_group_rate.py tests/test_iam_confirmation.py
cmd=(python -m experiments.iam_extension.group_rate "$root" "$seed/base_model")
if [[ "$cell" == preflight ]]; then
    "${cmd[@]}" report "$root/preflight-$SLURM_JOB_ID"
    exit 0
fi
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv
for arm in "${@:?provide iam and/or adamw}"; do
    date -u
    "${cmd[@]}" run "$scratch" "$cell" "$arm"
done
date -u
