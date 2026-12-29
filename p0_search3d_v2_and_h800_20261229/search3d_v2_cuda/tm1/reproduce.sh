#!/bin/bash
# In the sealed delivery this command only verifies both receipts.
set -euo pipefail
cd "$(dirname "$0")"
export BASE=/inspire/ssd/project/sais-bio/public/xiangwenkai_zh
export B="$BASE/work_tbm_p0_search3d_v2_20261229"
export BA="$B/audit" DIAG="$B/codex2_gpu1_audit_and_h800/dev54_usalign_structure_diagnostic.json"
export NVCC=/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/evo2/bin/nvcc
if [[ -f ../WAVE1B_CODEX1.sha256 ]];then
    cd ..
    sha256sum -c --quiet WAVE1A_CODEX1.sha256
    sha256sum -c --quiet WAVE1B_CODEX1.sha256
    exit 0
fi
taskset -pc 32-47,96-111 "$$"
export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
export TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/tmp" CUDA_CACHE_PATH="$PWD/tmp/cuda" XDG_CONFIG_HOME="$PWD/tmp"
mkdir -p "$CUDA_CACHE_PATH"
cat /sys/fs/cgroup/memory.current /sys/fs/cgroup/memory.max
nvidia-smi -i 0
bash gpu_build.sh
bash scalar_build.sh
python3 -B resources.py
python3 -B a0_test.py
python3 -B capacity.py
python3 -B dev54.py
bash verify_build.sh
python3 -B verify_fine.py
python3 -B pair_audit.py
python3 -B check_delivery.py
