#!/bin/bash
set -euo pipefail
mkdir -p tmp/cuda
export TMPDIR="$PWD/tmp" CUDA_CACHE_PATH="$PWD/tmp/cuda" OMP_NUM_THREADS=1
NVCC=/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/evo2/bin/nvcc
G=/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_ultra_rna_template_20261228
python3 -B prepare.py
g++ -std=c++17 -march=native -O3 -fno-fast-math -ffp-contract=off -fPIC -fopenmp -shared scalar.cpp -Wl,-rpath,"$G/phase1_exec/audit" -L"$G/phase1_exec/audit" -l:affine_ref.so -o libscalar.so
"$NVCC" --version >ptxas.log
if ! "$NVCC" -std=c++17 -O3 -arch=sm_89 --fmad=false --prec-div=true --prec-sqrt=true --ftz=false -Xcompiler=-fPIC -Xptxas=-v --cudart=static -shared search3d_v2.cu -o tmp/libv2.so >>ptxas.log 2>&1;then tail -n 44 ptxas.log;exit 1;fi
mv tmp/libv2.so libsearch3d_v2_gpu.so
grep -E 'spill|registers' ptxas.log|cut -c1-130|tail -16
sha256sum libsearch3d_v2_gpu.so libscalar.so
