#!/usr/bin/env bash
# Run on the assigned node from a fresh subdirectory of track_T1_oracle_and_priors.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
if [[ "$(awk '/^Cpus_allowed_list/{print $2}' /proc/self/status)" != "32-47,96-111" ]];then
 exec taskset -c 32-47,96-111 bash "$0" "$@"
fi
export BASE=/inspire/ssd/project/sais-bio/public/xiangwenkai_zh
export UP=/inspire/ssd/project/sais-bio/public/xiangwenkai
export T="$BASE/work_tbm_upperbound_20261225" RI="$BASE/RFMcoFold_deployment_20261202/rinalmo"
export RB="$UP/anaconda3/envs/venv_rnacmap2/bin" CM="$UP/data/rfam/Rfam.cm.gz"
src="$(dirname "$(realpath "$0")")"
export E="$src/replay_$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$E"
cp "$src"/*.py "$src"/align.cpp "$src"/rfam.sh "$src"/INPUT_SHA256SUMS "$E/"
cd "$E"
mkdir -p tmp logs
export HOME="$E" TMPDIR="$E/tmp" XDG_CACHE_HOME="$E/.cache" MPLCONFIGDIR="$E/.mpl"
cat /sys/fs/cgroup/memory.current /sys/fs/cgroup/memory.max
nvidia-smi -i 0 --query-gpu=name,memory.free --format=csv
sha256sum --quiet -c INPUT_SHA256SUMS
g++ -O3 -ffp-contract=off -march=native -shared -fPIC -std=c++17 align.cpp -o align.so
bash rfam.sh >logs/rfam.log
python3 -Bu rfam_pp.py
cp tmp/rfam/*.tbl rfam/
python3 -Bu rank.py seq
python3 -Bu rank.py geo
python3 -Bu embed.py
python3 -Bu similarity.py
python3 -Bu candidates.py 4
python3 -Bu mosaic.py
python3 -Bu retrieval.py 2
python3 -Bu ledger.py
python3 -Bu time_control.py
python3 -Bu audit.py
python3 -Bu diagnostics.py
"$UP"/anaconda3/envs/colabfold_search/bin/python -B figure.py
python3 -Bu report.py
printf 'Results in %s\n' "$E"
