#!/usr/bin/env bash
set -euo pipefail
umask 077
root=${1:?shared screen root}
shared=/shared/sky/$(id -un)
seed="$shared/relex-iam-extended-20261215/seed-4b"
cache=/tmp/relex-kk-clean-20261216
mkdir -p "$cache" "$HOME/.cache/relex_replication"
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
export VLLM_USE_FLASHINFER_SAMPLER=0 NCCL_CONF_FILE="$PWD/experiments/engram/nccl.conf"
(
    cd "$seed/base_model"
    sha256sum -c - <<'SUMS'
4c807e2503d68ae373d508689d00a41f4b33f33c2536da97ab81a20caddc1241  model-00001-of-00003.safetensors
f4707585548b2fc75a6b1d732e8465c62040a8699903c32850781beeb9b27826  model-00002-of-00003.safetensors
c7b1aa8fb672de2e00423c99876926022e50b18d4f0d140670788510a27f9965  model-00003-of-00003.safetensors
SUMS
)
