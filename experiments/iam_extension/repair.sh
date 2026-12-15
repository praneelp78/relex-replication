#!/usr/bin/env bash
# Two-rank, training-only development screen. Keep it outside the long-run tree.
set -euo pipefail
umask 077
parent="/shared/sky/$(id -un)"
seed="$parent/relex-iam-extended-20261215/seed-8b"
root="$parent/relex-iam-repair-20261215"
cache=/tmp/relex-iam-extension-20261215
mkdir -p "$root/logs" "$HOME/.cache/relex_replication"
exec 9>"$root/repair.lock"
flock -n 9
exec > >(tee -a "$root/logs/repair-${SLURM_JOB_ID}.log") 2>&1
date -u
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv
sha256sum relex_replication/{envs,train,input_aware_muon}.py experiments/iam_extension/repair*
cp -rn "$parent/relex-kk-geometry-2004/public-data/." "$HOME/.cache/relex_replication/"
export HF_HUB_OFFLINE=1 HF_HOME="$cache/hf"
export TORCHINDUCTOR_CACHE_DIR="$cache/repair/inductor" TRITON_CACHE_DIR="$cache/repair/triton"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONHASHSEED=1 VLLM_WORKER_MULTIPROC_METHOD=spawn TOKENIZERS_PARALLELISM=false
export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1
export CC="$parent/toolchain/env/bin/gcc" CXX="$parent/toolchain/env/bin/g++"
envdir="$cache/env-$(cat requirements{,-cpu}.txt | sha256sum | cut -c1-12)"
test -f "$envdir/.ready"
export CUDA_HOME="$envdir/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$envdir/bin:$CUDA_HOME/bin:$parent/toolchain/env/bin:$PATH"
python -c 'import torch; assert torch.cuda.device_count()==2'
(cd "$seed"
echo 'ee1b59550a8d1fae8fc3e929f2bf4402a8d0812603fcd3d8d89a85b97f3edf08  SHA256SUMS' |sha256sum -c -
grep '  base_model/' SHA256SUMS |sha256sum -c -)
python -m pytest -q tests/test_iam_distributed.py tests/test_input_aware_muon.py tests/test_iam_repair.py
# Preserve the rest of the comparisons if an individual arm fails.
failed=0
consecutive=0
for arm in "${@:?specify the arms to run}"; do
    echo "Starting $arm at $(date -u)"
    if python -m experiments.iam_extension.repair "$root" "$seed/base_model" "$arm"; then
        consecutive=0
    else
        echo "Failed $arm at $(date -u)" >&2
        failed=1
        consecutive=$((consecutive+1))
        if ((consecutive == 2)); then break; fi
    fi
done
date -u
exit "$failed"
