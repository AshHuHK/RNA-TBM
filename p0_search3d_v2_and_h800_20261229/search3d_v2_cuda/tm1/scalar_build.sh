#!/bin/bash
set -euo pipefail
g++ -std=c++17 -O3 -fno-fast-math -ffp-contract=off -fPIC -shared scalar.cpp -o libscalar_tm1.so
