#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export TMPDIR="$PWD/tmp"
echo '9bc95cfec3a9829c57fe94b8ac85f870b61d88c069953e7ee260ba098bfaf771  oracle/scalar_tm1.cpp' | sha256sum -c -
python3 -B - <<'PY'
from pathlib import Path
a=Path("oracle/scalar_tm1.cpp").read_text()
x="h[k]=h[k]+x*(y[k]*w);"
assert a.count(x)==1
Path("tmp/tm1_order.cpp").write_text(a.replace(x,"h[k]=h[k]+(x*w)*y[k];"))
PY
g++ -std=c++17 -O3 -ffp-contract=off -fno-fast-math -fno-tree-vectorize -shared -fPIC tmp/tm1_order.cpp -o tmp/order.so
