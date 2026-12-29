#!/bin/bash
set -euo pipefail
mkdir -p tmp/cuda
export TMPDIR="$PWD/tmp" CUDA_CACHE_PATH="$PWD/tmp/cuda"
(cd ..;echo "4323626919f15ea5f031babf0a0ba2a747ac40f4371a17f97b997351e1061da6  WAVE1A_CODEX1.sha256"|sha256sum -c --quiet;sha256sum --quiet -c WAVE1A_CODEX1.sha256)
echo "30fe94dff22439a34347baf83fa2ea47cfd91c59d86447a93a47036072cd3c25  $BA/WAVE1A_DIAGNOSTIC_AND_WAVE1B_SPEC.md"|sha256sum -c --quiet
"$NVCC" --version >ptxas_tm1.log
if ! "$NVCC" -std=c++17 -O3 -arch=sm_89 --fmad=false --prec-div=true --prec-sqrt=true --ftz=false -Xcompiler=-fPIC -Xptxas=-v --cudart=static -shared search3d_v2_tm1.cu -o tmp/libtm1.so >>ptxas_tm1.log 2>&1;then tail -n 45 ptxas_tm1.log;exit 1;fi
mv tmp/libtm1.so ../libsearch3d_v2_tm1_gpu.so
grep -E 'spill|registers' ptxas_tm1.log|cut -c1-120 |tail -18
sha256sum ../libsearch3d_v2_tm1_gpu.so
