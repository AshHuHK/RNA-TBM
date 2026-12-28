#!/bin/bash
set -euo pipefail
cd ../audit
echo '22c94bc4508e5e25309dece79266d88787a6286f3c87a27e74114ac273095d7b  PHASE3_FROZEN_MANIFEST.json'|sha256sum -c -
echo 'c283dff0afd56c02d46734b5b17b2301b2acb4ab4beaf29a239276f620cfb39a  PHASE3_FROZEN_INPUTS.sha256'|sha256sum -c -
test "$(wc -l < PHASE3_FROZEN_INPUTS.sha256)" = 24
sha256sum -c PHASE3_FROZEN_INPUTS.sha256
python3 -B - <<'PY'
import numpy as np, json
from pathlib import Path
p=json.loads(Path("PHASE3_FROZEN_MANIFEST.json").read_text())
assert {k.split("  ",1)[1]:k.split()[0] for k in Path("PHASE3_FROZEN_INPUTS.sha256").read_text().splitlines()}=={v["path"]:v["sha256"] for v in p["pinned_artifacts"].values()}
with np.load(p["fixed_search3d_protocol"]["panel"],allow_pickle=False)as z:
    for k in z.files:
        a=z[k]
        print(k,a.shape,a.dtype,(a.min(),a.max()) if a.dtype.kind in 'fiu' else 'labels')
PY
