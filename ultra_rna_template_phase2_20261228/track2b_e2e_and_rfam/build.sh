#!/bin/bash
set -eu
cd "$(dirname "$0")"
export TMPDIR="$PWD/tmp"
mkdir -p "$TMPDIR"
g++ --version | head -1
g++ -O3 -std=c++17 -fno-fast-math -ffp-contract=off -march=native -fPIC -shared -Wall -Wextra pair_c2f_exact.cpp -o pair_c2f_exact.so
sha256sum pair_c2f_exact.cpp pair_c2f_exact.so
