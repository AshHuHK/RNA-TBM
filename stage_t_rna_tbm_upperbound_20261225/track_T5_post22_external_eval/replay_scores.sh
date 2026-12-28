#!/usr/bin/env bash
# CPU-only replay from the sealed maps and the saved metric rows.
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd -P)
cd "$src"
export T="$(dirname "$src")"
export BASE="$(dirname "$T")" T1="$T/track_T1_oracle_and_priors" T3="$T/track_T3_pure_tbm_breakthrough"
export SYNC="$BASE/group_sync_20261222_4090" W15="$BASE/work_rfm_lw_ssadapter_20261221/wave15_overnight_omni_20261222"
export PROTENIX_ROOT_DIR=/inspire/ssd/project/sais-bio/public/xiangwenkai
export CUDA_VISIBLE_DEVICES=0 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
py="$PROTENIX_ROOT_DIR/anaconda3/envs/colabfold_search/bin/python"
if [ -e SHA256SUMS ];then sha256sum --check --quiet SHA256SUMS;fi
sha256sum --check --quiet BLIND_POST22.sha256
mkdir -p "$src/tmp"
w=$(mktemp -d "$src/tmp/replay.XXXXXXXX")
trap 'cd "$src" && rm -rf -- "$w"' EXIT
export HOME="$w" E="$w" TMPDIR="$w" STAGE="$w" T5_MODE=blind
for f in input blind protenix_v05_post22_preds features sto t5_best_pure_tbm_preds t5_budget40_preds rfam evaluation;do ln -s "$src/$f" "$w/$f";done
cp -- *.py *.sh *.sha256 affine.so PLAN.json BLIND_QC.json exposure.json rf5_pp.json CIF_roundtrip.tsv UNLOCK.json "$w/"
cd "$w"
for f in summary5.py verify5.py sensitivity5.py report5.py;do taskset -c 32-47,96-111 "$py" -Bu "$f" >"$f.log";done
for f in t5_post22_summary.json t5_post22_per_query.tsv t5_aggregate.tsv t5_matched_means.tsv t5_contrasts.tsv REPLAY_QC.json sensitivity5.json T5_REPORT.md T5_TABLES.md;do cmp "$src/$f" "$f";done
echo '9/9 identical files, no target read during replay.'
