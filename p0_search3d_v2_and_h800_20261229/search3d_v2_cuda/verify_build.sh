#!/bin/bash
set -euo pipefail
g++ -std=c++17 -O3 -fno-fast-math -ffp-contract=off -fPIC -shared verify_fine.cpp -Wl,-rpath,"$G/phase1_exec/audit" -L"$G/phase1_exec/audit" -l:affine_ref.so -o libverify_fine.so
gcc -std=c11 -Wall -Werror abi_check.c -L. '-Wl,-rpath,$ORIGIN' -lsearch3d_v2_gpu -o abi_check
./abi_check
