#!/bin/bash
set -eu
g++ -std=c++17 -O3 -fno-fast-math -ffp-contract=off -march=native -fPIC -shared -Wall -Wextra finish.cpp -o libfinish4.so
sha256sum libfinish4.so
ldd libfinish4.so
