#!/usr/bin/env bash
set -euo pipefail
if [[ "$(awk '/^Cpus_allowed_list/{print $2}' /proc/self/status)" != "32-47,96-111" ]];then
 exec taskset -c 32-47,96-111 bash "$0"
fi
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 T3_MODE=blind
export BASE=/inspire/ssd/project/sais-bio/public/xiangwenkai_zh
export UP=/inspire/ssd/project/sais-bio/public/xiangwenkai
export T="$BASE/work_tbm_upperbound_20261225"
export CP="$T/shared_corpus" T1="$T/track_T1_oracle_and_priors" T2="$T/track_T2_protenix_and_ts14k"
export W15="$BASE/work_rfm_lw_ssadapter_20261221/wave15_overnight_omni_20261222"
export BOL="$UP/anaconda3/envs/boltz/bin/python" PYSC="$UP/anaconda3/envs/colabfold_search/bin/python" RB="$UP/anaconda3/envs/venv_rnacmap2/bin" CM="$UP/data/rfam/Rfam.cm.gz"
src="$(dirname "$(realpath "$0")")"
export E="$src/replay_$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$E"
cp "$src"/*.py "$src"/*.cpp "$src"/rfdev.sh "$E/"
cd "$E"
mkdir -p tmp logs
export HOME="$E" TMPDIR="$E/tmp" XDG_CACHE_HOME="$E/.cache" MPLCONFIGDIR="$E/.mpl" CUDA_CACHE_PATH="$E/.nv"
cat /sys/fs/cgroup/memory.current /sys/fs/cgroup/memory.max
nvidia-smi -i 0 --query-gpu=name,memory.free --format=csv
g++ -march=native -O3 -std=c++17 cluster.cpp -o cluster
g++ -O3 -std=c++17 -march=native -fPIC -shared affine.cpp -o affine.so
python3 -B -c 'from core3 import *;print(*seqs,sep="\n")' >tmp/seqs
./cluster <tmp/seqs >cluster_edges.tsv
python3 -Bu split.py
bash rfdev.sh >logs/rf.log 2>&1
"$BOL" -Bu dev2d.py
python3 -Bu align3.py
python3 -Bu devfit.py
python3 -Bu lock.py
sha256sum -c LOCKED.sha256
"$PYSC" -Bu predict.py
"$PYSC" -Bu seal.py
sha256sum --quiet -c BLIND.sha256
T3_MODE=evaluation "$PYSC" -Bu evaluate3.py
python3 -Bu statistics3.py
"$PYSC" -Bu controls.py
T3_MODE=evaluation "$PYSC" -Bu audit3.py
python3 -Bu contrasts.py
"$PYSC" -Bu chart3.py
python3 -Bu report3.py
printf 'Replayed in %s\n' "$E"
