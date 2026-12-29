#!/bin/bash
set -euo pipefail
g++ -std=c++17 -O3 -fno-fast-math -ffp-contract=off -fPIC -shared verify_fine.cpp scalar.cpp -o libverify_fine.so
gcc -std=c11 -Wall -Werror abi_check.c -L.. '-Wl,-rpath,$ORIGIN/..' -lsearch3d_v2_tm1_gpu -o abi_check
./abi_check
