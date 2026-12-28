set -euo pipefail
python3 - <<'PY'
from pathlib import Path
import json
S=json.load(open('meta/sequences.json'))
Path('rfam/library.fa').write_text(''.join(f'>s{i}\n{s}\n'for i,s in enumerate(S)))
PY
cd rfam
"$RB"/cmscan --cpu 1 --noali --rfam --cut_ga --toponly --tblout library.tbl Rfam.cm library.fa >library.log
wc -l library.tbl
