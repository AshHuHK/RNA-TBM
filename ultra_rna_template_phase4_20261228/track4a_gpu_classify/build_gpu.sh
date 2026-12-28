#!/bin/bash
set -euo pipefail
python3 -B extract.py
"$NVCC" --version
"$NVCC" -std=c++17 -O3 -arch=sm_89 --fmad=false --prec-div=true --prec-sqrt=true --ftz=false -Xcompiler=-fPIC -Xptxas=-v --cudart=static -shared classify.cu -o libclassify4.so
sha256sum libclassify4.so
