#!/usr/bin/env bash
# Set up an isolated four-rank arm. The preflight path needs no GPU.
set -euo pipefail
umask 077
parent="/shared/sky/$(id -un)"
seed="$parent/relex-iam-extended-20261215/seed-8b"
root="$parent/relex-iam-confirmation-20261215"
cache=/tmp/relex-iam-confirmation-20261215
mkdir -p "$root/logs" "$cache" "$HOME/.cache/relex_replication"
exec 9>"$root/confirmation.lock"
flock -n 9
exec > >(tee "$root/logs/confirmation-$SLURM_JOB_ID-${SLURM_STEP_ID:-main}-$(date +%s).log") 2>&1
date -u
hostname
sha256sum experiments/iam_extension/{confirmation*,repair*.py} relex_replication/{train,input_aware_muon}.py
cp -rn "$parent/relex-kk-geometry-2004/public-data/." "$HOME/.cache/relex_replication/"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=1 VLLM_WORKER_MULTIPROC_METHOD=spawn TOKENIZERS_PARALLELISM=false
export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 HF_HUB_OFFLINE=1 HF_HOME="$cache/hf"
export TORCHINDUCTOR_CACHE_DIR="$cache/inductor" TRITON_CACHE_DIR="$cache/triton"
export CC="$parent/toolchain/env/bin/gcc" CXX="$parent/toolchain/env/bin/g++"
envdir=/tmp/relex-iam-extension-20261215/env-$(cat requirements{,-cpu}.txt | sha256sum | cut -c1-12)
if ! test -f "$envdir/.ready"; then
    envdir=/tmp/relex-iam-restart-20261215/env
fi
test -x "$envdir/bin/python"
export CUDA_HOME="$envdir/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$envdir/bin:$CUDA_HOME/bin:$parent/toolchain/env/bin:$PATH"
(
    cd "$seed"
    echo 'ee1b59550a8d1fae8fc3e929f2bf4402a8d0812603fcd3d8d89a85b97f3edf08  SHA256SUMS' | sha256sum -c -
    grep '  base_model/' SHA256SUMS | sha256sum -c -
)
if [[ ${1:-} == prepare ]]; then
    python -m experiments.iam_extension.confirmation prepare "$root" --base "$seed/base_model"
    sha256sum "$root"/{plan,iam,iam-m90,eval}.json
    date -u
    exit 0
fi
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv
python -m pytest -q tests/test_iam_confirmation.py tests/test_iam_repair.py tests/test_input_aware_muon.py
for arm in "${@:?provide iam, iam-m90 or both}"; do
    echo "Starting $arm at $(date -u)"
    python -m experiments.iam_extension.confirmation run "$root" "$arm" --base "$seed/base_model"
done
if [[ -f "$root/dev/iam/raw-100/summary.json" && -f "$root/dev/iam-m90/raw-100/summary.json" ]]; then
    python -m experiments.iam_extension.confirmation_readout "$root" "$root/report-$SLURM_JOB_ID"
fi
date -u
