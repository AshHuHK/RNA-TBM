#!/bin/bash
set -eu
cd ../audit
echo "4e338c9526fa1f787a5691652c994d8000a32639f2f907785bd2ddeed94579b1  PHASE4_FROZEN_MANIFEST.json"|sha256sum -c -
echo "ba2241fb47243a879075c0c3268387c584a5ebd3f8e0126b99a33df9b62a4c0c  PHASE4_FROZEN_INPUTS.sha256"|sha256sum -c -
test "$(wc -l < PHASE4_FROZEN_INPUTS.sha256)" -eq 25
sha256sum -c PHASE4_FROZEN_INPUTS.sha256
exec python3 -B - <<'PY'
import json,os,ctypes as c
from pathlib import Path
mf=json.loads(Path('PHASE4_FROZEN_MANIFEST.json').read_text())
assert {v['path']:v['sha256'] for v in mf['pinned_artifacts'].values()}=={l.split('  ',1)[1]:l.split()[0]for l in Path('PHASE4_FROZEN_INPUTS.sha256').read_text().splitlines()}
def threads():return [(t.name,(t/'comm').read_text().strip())for t in Path('/proc/self/task').iterdir()]
print('start',threads())
lib=c.CDLL('libcuda.so.1')
assert lib.cuInit(0)==0
print('cuInit',threads())
ptr=c.c_void_p()
assert lib.cuDevicePrimaryCtxRetain(c.byref(ptr),0)==0 and lib.cuCtxSetCurrent(ptr)==0
print('primary',threads())
assert lib.cuCtxSetCurrent(None)==0 and lib.cuDevicePrimaryCtxRelease(0)==0
print('exit',threads())
PY
