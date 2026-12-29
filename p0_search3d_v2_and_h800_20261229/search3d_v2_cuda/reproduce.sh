#!/bin/bash
# Run a new diagnostic in an authorized clean copy of this source directory.
set -euo pipefail
export BASE=/inspire/ssd/project/sais-bio/public/xiangwenkai_zh
export BA="$BASE/work_tbm_p0_search3d_v2_20261229/audit"
export G="$BASE/work_ultra_rna_template_20261228"
export X2="$G/phase2_exec/track2a_cuda_v2"
export NVCC=/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/evo2/bin/nvcc
cd "$(dirname "$0")"
if [[ -e WAVE1A_CODEX1.sha256 ]]; then sha256sum -c --quiet WAVE1A_CODEX1.sha256; exit 0; fi
taskset -pc 32-47,96-111 "$$"
export OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=0
export TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/tmp" CUDA_CACHE_PATH="$PWD/tmp/cuda" XDG_CONFIG_HOME="$PWD/tmp"
mkdir -p "$CUDA_CACHE_PATH"
cat /sys/fs/cgroup/memory.current /sys/fs/cgroup/memory.max
nvidia-smi -i 0
bash build.sh
python3 -B resources.py
python3 -B a0_test.py
python3 -B capacity.py
python3 -B dev54.py
python3 -B a2_test.py negative
python3 -B a2_test.py
bash verify_build.sh
python3 -B verify_fine.py
python3 -B check_delivery.py
