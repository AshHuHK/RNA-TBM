#!/bin/bash
set -euo pipefail
test -s BLIND.sha256
test ! -e UNLOCK.json
python3 -B -u eval_shared.py
echo '所有预测与决策已校验锁定，独立评估 195 个样本、2D 标签和 4680 个模板映射' > STATUS
python3 -B -u eval_a.py > logs/evala.log 2>&1 &
pa=$!
"$GPY" -B -u eval_b.py > logs/evalb.log 2>&1 &
pb=$!
python3 -B -u eval_c.py 0 3 > logs/evalc0.log 2>&1 &
pc0=$!
python3 -B -u eval_c.py 1 3 > logs/evalc1.log 2>&1 &
pc1=$!
python3 -B -u eval_c.py 2 3 > logs/evalc2.log 2>&1 &
pc2=$!
err=0
for pid in "$pa" "$pb" "$pc0" "$pc1" "$pc2";do
 wait "$pid" || err=1
done
if [[ "$err" == 1 ]];then echo 'Check worker logs';exit 1;fi
python3 -B -u eval_c.py --summary
echo '三路测评均已完成，正在复核排名、分层和逐查询差异' > STATUS
