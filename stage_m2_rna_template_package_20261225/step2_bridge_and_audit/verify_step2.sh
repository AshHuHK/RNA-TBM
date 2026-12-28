#!/usr/bin/env bash
# 4090 node replay. Evidence is written into a fresh directory, leaving the signed results unchanged.
set -euo pipefail
umask 077
taskset -pc 48-63,112-127 "$$" >/dev/null
export CUDA_VISIBLE_DEVICES=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=20261225
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 NVIDIA_TF32_OVERRIDE=0 LAYERNORM_TYPE=torch
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
stage="$(cd "$(dirname "$0")" && pwd -P)"
export M2_PROJECT="$(dirname "$(dirname "$stage")")"
export STEP1="$(dirname "$stage")/step1_pool_and_t3"
export F189="$M2_PROJECT/group_sync_20261218/work_codex2/m1b_frozen_manifest_189"
export PROTENIX_ROOT_DIR="$(dirname "$M2_PROJECT")/xiangwenkai"
export P3="$PROTENIX_ROOT_DIR/Protenix_v3"
om="$M2_PROJECT/work_protenix_v2_rna_20261224/omniv21_work"
py="$PROTENIX_ROOT_DIR/anaconda3/envs/protenix/bin/python"
export PATH="$(dirname "$py"):$PATH"
export PYTHONPATH="$stage:$P3:$om:$om/..:$F189"
export M2_AUDIT_PYTHON=/opt/conda/bin/python3
export M2_MANIFEST_SHA=51cd40c3cdc555b78384c8027bd3a8926220c1600310a4801f35bb52a43ffd60
mkdir -p "$stage/tmp"
run="$(mktemp -d "$stage/tmp/verify.XXXXXXXX")"
echo "Verification directory $run"
cd "$run"
mkdir -p checks scratch/.cache/torch/kernels
export HOME="$run/scratch" TMPDIR="$run/scratch" XDG_CACHE_HOME="$run/scratch/.cache"
export CUDA_CACHE_PATH="$HOME/.nv" MPLCONFIGDIR="$HOME/.mpl" TORCH_HOME="$HOME/.torch"
export TORCH_EXTENSIONS_DIR="$HOME/.extensions" TRITON_CACHE_DIR="$HOME/.triton" TORCHINDUCTOR_CACHE_DIR="$HOME/.inductor"
case "${1:-all}" in
  all|A|B|C|C4|replay|help) ;;
  *) echo "Use all, A, B, C, C4, replay or help" >&2; exit 1;;
esac
if [[ ${1:-all} == all || ${1:-all} == A ]]; then
  "$py" -B -u "$stage/check_cpu.py"
fi
if [[ ${1:-all} == all || ${1:-all} == B ]]; then
  "$py" -B -u "$stage/check_gpu.py"
fi
if [[ ${1:-all} == all || ${1:-all} == C ]]; then
  "$py" -B -u "$stage/check_release_reader.py"
  "$py" -B -u "$stage/audit_step1_pack.py" --stage all
fi
if [[ ${1:-all} == replay || ${1:-all} == C4 ]]; then
  "$M2_AUDIT_PYTHON" -B -u "$stage/audit_step1_pack.py" --stage "$1"
fi
if [[ ${1:-all} == help ]]; then
  "$py" -B "$stage/stage1g_omniv2_msa_tpl_train.py" --help
  "$py" -B "$stage/m2_rna_tpl_eval.py" --help
fi

