set -euo pipefail
head -3 "$T1"/INPUT_SHA256SUMS > meta/external_sha256
sha256sum --quiet -c meta/external_sha256
python3 -Bu embed_m2.py
