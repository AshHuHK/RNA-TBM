#!/usr/bin/env bash
set -euo pipefail
test "$PWD" = "$STAGE"
test -f RUNTIME_CHECKS.json
d="$(cat tmp/local_dir)"
test "$(cat "$d/owner")" = "$PWD"
export PYTHONHOME="$(dirname "$(dirname "$(readlink -f "$GPY")")")"
export PYTHONPATH="$d:$PYTHONPATH"
libs="$d/torch/lib"
for x in "$d"/nvidia/*/lib;do libs="$libs:$x";done
export LD_LIBRARY_PATH="$libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$d/bin/python" -B -u "$@"
