#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
export TMPDIR="$PWD/tmp" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OMP_THREAD_LIMIT=4 OMP_DYNAMIC=FALSE
mkdir -p "$TMPDIR"
g++ -std=c++17 -march=native -fno-fast-math -ffp-contract=off -O3 -fPIC -shared -fopenmp avx512.cpp -o libavx512.so
if [ "${1:-}" = build ];then exit 0;fi
exec 9<../audit/TIMING_LOCK
flock -x 9
exec taskset -c 32-47,96-111 python3 -Bu avx512_check.py
