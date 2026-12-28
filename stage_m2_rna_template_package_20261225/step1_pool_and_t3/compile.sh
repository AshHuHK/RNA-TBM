set -eu
g++ -O3 -std=c++17 -fno-fast-math -ffp-contract=off -march=native lcs85.cpp -o lcs85
g++ -O3 -std=c++17 -fno-fast-math -ffp-contract=off -march=native -shared -fPIC affine.cpp -o affine.so
