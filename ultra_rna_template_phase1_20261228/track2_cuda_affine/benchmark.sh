#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
export TMPDIR="$PWD/tmp" CUDA_CACHE_PATH="$PWD/tmp/cuda" XDG_CACHE_HOME="$PWD/tmp"
mkdir -p "$TMPDIR"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export OMP_THREAD_LIMIT=4 OMP_DYNAMIC=FALSE NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
(cd ../audit && sha256sum -c --quiet FROZEN_INPUTS.sha256)
exec 9<../audit/TIMING_LOCK
printf 'Waiting on TIMING_LOCK %s\n' "$(date -u --iso-8601=seconds)"
flock -x 9
exec taskset -c 32-47,96-111 python3 -Bu bench.py controller "${1:-6}"
