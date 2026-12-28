#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
export TMPDIR="$PWD/tmp" CUDA_CACHE_PATH="$PWD/tmp/cuda"
mkdir -p "$TMPDIR"
NVCC=/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/evo2/bin/nvcc
"$NVCC" --version
g++ --version
"$NVCC" -std=c++17 -O3 -arch=sm_89 --fmad=false --prec-div=true --prec-sqrt=true --ftz=false -Xcompiler=-fPIC -Xptxas=-v -shared --cudart=static ultra_affine.cu -o libultra_affine.so
g++ -std=c++17 -O3 -march=native -fno-fast-math -ffp-contract=off -fopenmp -fPIC -shared ref_batch.cpp -Wl,-rpath,'$ORIGIN/../audit' -L../audit -l:affine_ref.so -o libref_batch.so
