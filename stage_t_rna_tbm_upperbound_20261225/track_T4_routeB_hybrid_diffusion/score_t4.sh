#!/bin/bash
set -euo pipefail
test -s BLIND_T4.sha256
test ! -e OPEN_EVAL.json
"$GPY" -B -u eval_t4.py --unlock
pids=()
for i in 0 1 2 3; do
 "$GPY" -B -u eval_t4.py "$i" 4 >"logs/t4eval$i.log" 2>&1 &
 pids+=("$!")
done
err=0
for p in "${pids[@]}";do wait "$p"||err=1;done
test "$err" == 0
"$GPY" -B -u summary_t4.py
