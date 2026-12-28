#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
export TMPDIR="$PWD/tmp" CUDA_CACHE_PATH="$PWD/tmp/cuda"
mkdir -p "$TMPDIR"
NVCC=/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/evo2/bin/nvcc
"$NVCC" --version
g++ -dumpfullversion
COMMON=(-std=c++17 -march=native -O3 -fno-fast-math -ffp-contract=off -fPIC)
NVFLAGS=(-std=c++17 -O3 -arch=sm_89 --fmad=false --prec-div=true --prec-sqrt=true --ftz=false -Xcompiler=-fPIC -Xptxas=-v --cudart=static)
REF=(-Wl,-rpath,'$ORIGIN/../../phase1_exec/audit' -L../../phase1_exec/audit -l:affine_ref.so)
g++ "${COMMON[@]}" -c fallback.cpp -o "$TMPDIR/geom-fallback.o"
g++ "${COMMON[@]}" -fopenmp -shared rigid_cpu.cpp "${REF[@]}" -o librigid_cpu.so
"$NVCC" "${NVFLAGS[@]}" -shared rigid_gpu.cu "$TMPDIR/geom-fallback.o" -o librigid_gpu.so
