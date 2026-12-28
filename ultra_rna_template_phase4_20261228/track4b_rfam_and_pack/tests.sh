#!/usr/bin/env bash
set -euo pipefail
W="$PWD"
export PYTHONPATH="$W/offline/${1:-measured}"
export ULTRA_RTBM_TEST_CACHE="$(dirname "$(dirname "$ULTRA_RTBM_MANIFEST")")/track3b_pkg_and_cpu/mmap_dev"
export ULTRA_RTBM_GEOM3D_ADAPTER="$PYTHONPATH/ultra_rtbm/geom3d_adapter.py"
cd offline/empty
exec python3 -B -m unittest discover -v -s "$W/pkg/tests"
