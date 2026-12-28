#!/usr/bin/env bash
set -euo pipefail
here="$PWD"
name="${1:-site}"
test ! -e "offline/$name"
cp -r pkg "offline/$name-source"
unset PYTHONPATH
cd offline/empty
python3 -B -m pip install --no-build-isolation --no-index --no-deps --no-compile --target "$here/offline/$name" "$here/offline/$name-source"
PYTHONPATH="$here/offline/$name" "$here/offline/$name/bin/ultra-tbm" rfam --help
