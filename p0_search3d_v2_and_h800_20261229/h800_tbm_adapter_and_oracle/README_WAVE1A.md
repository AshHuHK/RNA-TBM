# §239 · Wave 1A · 独立复核与 H800 离线接口

交付范围为 4090 开发机制与合成契约。冻结输入清单 30/30 前后校验通过。未接触评测真值，未改写上游，未加载 H800 模型权重。连接器默认关闭生产使用。本树不含 H800 可直接部署的阈值、训练包或安全认证。

## A0 / A1 独立标量

- `oracle/scalar.cpp` 无 Codex #1 代码依赖。G++ 11.4.0，C++17，-O3、-ffp-contract=off、-fno-fast-math、-fno-tree-vectorize。行优先全局 DP、FP32 递推、FP64 固定序 Jacobi、每轮路径及重拟合后的 TM 与姿态一起保存。横纵 gap 同分优先延伸，H 同分按对角、减查询、减模板排序。尺寸使用稳定 int32 索引、宽计数与显式内存拒绝，不设 768/4096 编译上限。单对完整方向矩阵占 n×m 字节，CPU 用作审计参考。
- 从 oracle 目录调用 `scalar.run(x,y,fine=True)`。x、y 为原始 [L,3]，NaN 位点紧化后仍保留原始编号。默认 d0 与 TM 用原查询长度，若要隔离比较历史紧化 ABI 显式传 den。返回 base/best 为步索引，steps 中 0..11 对应四种子各三轮，12+4s+i 对应追加纯几何种子 s 的第 i 轮。maps 每行一份紧化映射，空缺 −1，full_map 为最终原长映射。summary.skip 的 0/1/2/3/4 表示执行、断点、无合格窗口、重复对应、退化。细排不重写粗排。每轮动作为 DP、回溯、按路径重拟合、用该拟合对该路径计 TM。
- `oracle/scalar_selftest.json` 含 106 个有效、6 个拒绝、6,176 次有效迭代，覆盖 4096² 与 4097²。84 例对冻结 CPU 的 12 轮 DP/TM、路径、拟合状态、赢家与旋转误差逐位一致。所有有效例检查粗排前缀、赢家保留和逐轮独立分数重放。新种子跨端及 Codex #1 宽核仍待 Wave 1B。

## 开发参照的语义边界

§238 和 `dev_pre2021_legal_manifest.json` 决定实际 54 条与 39,834 对，冻结正文残留 dev58 字样不作分母。两份 JSON 都含 queries[]、top1_row、top4_rows、top20_rows、原始 Top-20、每查询和全表 SHA。TSV 保留完整合法对、原长和有限长度两个 TM 及匹配数。结构 1 为 query，C1′ 用 PDB 三位小数，原始残基号 1-based，跳过非有限点。`-u 原查询长` 控制主排序，11 条有缺失。US-align 20261019 文本精度 5 位小数，按 TM 降序、原行号升序，PDB 和 UID 两集合去重。主参照有 1 个首位并列。两份表的顺序与每个合法列表 SHA 已逐项复验。

|文件前缀|参数|适用解释|
|---|---|---|
|dev54_usalign_reference|`-TMscore 1 -mol RNA -atom " C1'"`|遵照冻结命令。该版本帮助将 1 定义为相同残基编号叠合，不能据此评估任意插缺下的自由结构比对。|
|dev54_usalign_structure_diagnostic|`-TMscore 0 -mol RNA -atom " C1'"`|额外同池自由结构比对诊断，独立报告，不替换规定主参照。|

两种模式 Top-1 仅 14/54 一致，去重 Top-4 平均相交 23.61%。主模式换到紧化分母会改变 1 个首位。Wave 1B 应对两列分别报召回、粗排首次 K 和补排后覆盖，不能按结果挑选。即便 54/54 独立命中，单侧精确 95% 下界仅 94.60%。本轮耗时为开发作业，未占正式 TIMING_LOCK，不能用作基准测速。

## H3 工程验证

- `h800_tbm_adapter/snapshot_check.py` 对认证池 5,348 个 PDB 的原始 mmCIF 逐字节流式验签，共 30,963,040,977 B。snapshot_verified.tsv 的记录与注册表及 time257 交叉绑定。verify_pool 和 eligible_rows 在 retrieval.py，先验允许清单、禁表、真实快照、修订、身份、日期、长度与全池资格。128 个实体 × 8,182 行独立复算与 rules257 一致，合法 19,406 对。训练清单按原顺序每 PDB 一个 10–96 nt 实体，2020 年前 8 个，2020 年起 120 个。该便利样本不可用于外推接受率。
- build_hits 仅从校验过的只读 M2 构建器中提取无落盘评分函数，排除原写盘、复用和主入口。对合规池使用 NW、RiNALMo、Vienna、冻结 PairRidge15，标准集合限 20，medoid 只算一次。实际 Rfam 未运行，字段显式 null，CM 分支仅作合成边界测试。原始评分特征及 float64 大端位记录在 hit_ledger。fixture τ=0.25 未校准，缺 RiNALMo 关断。2,400 个候选中 321 个过门，按每查询 4 槽截取后 152 槽。46 个非空、82 个 K=0。
- adapter.py 的 gate_and_materialize / validate_pack 管理 ledger 和 accepted/<BUILD_ID>/，构建 ID 为规范化 manifest 的散列。只读路径不可原地替换。旧投影的 t3_scores 仍是 6 位、NPZ 为 float32，决策只读全精度。high_id 与结构源不得写入 accepted。读者应先以已校验 BUILD_ID 调用 interfaces.verified_provider，再使用 attach_verified 绑定实体与裁剪。
- `h3_128_entity_compat_report.json` 的两个原始模块均读取真实槽位，宿主嵌入器和 token 数组为合成替身。裸版在 46/46 个两锚裁剪仍激活，包装 46/46 清空。训练抽样及遮挡后再查 ≥3 非共线直接锚点，支持外蛋白/跨链直接残差为 0。未验证实际生成器下游传播。`h3_negative_tests.json` 共 65 项含阳性边界、负例与空 rank，全部通过。

## H1a 和 H2

H1a 仅记录影子建议。分数置乱、同掩码几何清零、坐标与帧联合置乱均不再产生原合成正例换序。刻意置入错误形状的两个不同支持时，错误诱饵赢得影子建议，发布结果零改变。由此不能签自动重排通过。RNP、多链、配体等全旁路，未更改任何实际排名。见 h1a_shadow_falsification.json。

H2 在 GPU 1 用合成张量和同一冻结模拟宿主测 111 末轮 Post-MSA 与 108 Pre-MSA。111 的门关闭互证、15,301 个参数、限幅 0.015。108 显式清零输出投影。隔离内存副本固定第 107 列，原版变 13 位，新对照 0 位。两臂均有逐位零步、第一步输出投影正梯度、第二步内部正梯度与直接支持外零残差。CPU 两 rank 本机 Gloo 的单侧空梯度等于单活基准，双空参数、优化器含权重衰减、EMA 均未改变。详见 h2_contract_report.json。H800 真实 DDP、训练效果、模型校准均未验证。

## 复核

已交付文件在本目录运行 `sha256sum -c WAVE1A_CODEX2.sha256`。下列复跑只在同深度的独立新副本运行，保留既有封单。项目根与冻结清单使用节点既有路径。环境采用 Python 3.11.9、PyTorch 2.4.0 和 NumPy 1.26.4。

```bash
set -e
taskset -pc 48-63,112-127 $$
export CUDA_VISIBLE_DEVICES=1 CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONDONTWRITEBYTECODE=1 GLOO_SOCKET_IFNAME=lo
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/tmp/cache" CUDA_CACHE_PATH="$PWD/tmp/cuda"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH"
sha256sum -c ../audit/P0_V2_FROZEN_INPUTS.sha256
g++ -std=c++17 -Wall -Wextra -O3 -ffp-contract=off -fno-fast-math -fno-tree-vectorize -shared -fPIC oracle/scalar.cpp -o oracle/libscalar.so
python3 oracle/scalar.py
python3 oracle/dev54_usalign.py 1 0
for script in snapshot_check score_entities adapter compat h1a_shadow_reranker h2_contract_tests negative_tests
do
    python3 "h800_tbm_adapter/$script.py"
done
python3 verify_wave1a.py
```

上游观测摘要、旧 Reader 哈希、输入与各报告的相互一致性见 wave1a_checks.json。证书中的绝对路径为原节点路径，独立副本应保留同一项目相对层级，重建时会产生该副本自己的路径标识。
