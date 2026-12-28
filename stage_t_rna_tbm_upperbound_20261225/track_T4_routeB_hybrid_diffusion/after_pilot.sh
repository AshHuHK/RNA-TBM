#!/bin/bash
set -euo pipefail
until test -s PILOT_PRED.sha256; do
 python3 -B -c 'from common import *; assert active()'
 sleep 5
done
sleep 1
test ! -e LOCKED_T4_CONFIG.json
"$GPY" -B -u gate_p.py >logs/t4gp.log 2>&1
sha256sum -c --quiet LOCKED_T4.sha256
python3 -B -u val_input.py >logs/t4vi.log 2>&1
echo '训练内 Gate-P 锁参完成，正在同步两路盲态模板实测原子与序列先验，双路各 5 个样本' > STATUS
"$GPY" -B -u observed.py val >logs/t4vo.log 2>&1 &
po=$!
"$GPY" -B -u ss_mask.py val >logs/t4vs.log 2>&1 &
ps=$!
bash use_local.sh infer.py val >logs/t4val.log 2>&1 &
pv=$!
err=0
for p in "$po" "$ps" "$pv";do wait "$p"||err=1;done
exit "$err"
