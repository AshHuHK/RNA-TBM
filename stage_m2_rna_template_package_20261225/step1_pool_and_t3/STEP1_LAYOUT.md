# Step 1 m2_v1 读取约定

以 agy 冻结文件为准。`m2_manifest.json` 顶层有六个版本字段、`samples` (list)、`entries` (list)、`sources` 及校验和。文件名以包根为基准。交付时以独立回执的 SHA-256 为信任起点。

- `samples` 与 `meta/samples.json` 逐条一致。含 `split, tag_or_pdb, target_pdb, copies`。集合名依次为 Stage1C_Train、Stage1C_Dev36、M1b_RNP_Train、M1b_RNP_Dev、Sealed71_Inputs。纯 RNA 用原列表序号作 0 基 copy_id，RNP 直接用 aid。RNP 每条有 `token_cols, res_idx, center_atom_names, representative_token_cols, index_sha256`，其中代表表是每个原残基对应的唯一绝对 C1′ 列。每个副本用 `key` 连接条目。
- `entries` 每条以 `meta/queries.json` 的一个 value 为基础。`key` 为 `target_pdb + "_" + raw_seq_sha256`，`seq` 与 `query_seq` 均为规范串。补充 `schema_version, status, reason, K, hits, npz_relpath, npz_sha256, size, eligibility_ledger, ledger_sha256`。即使空键也有零行 NPZ。字段及类型遵循冻结第 3 节。
- `hits` 按标准档再高同源档放置，`row` 0 基，`rank` 全局 1 基，`tier_rank` 本档 1 基。`pool_row` 为 `meta/input_pool.json` 原清单 0 基行号。`tpl_seq_sha256` 对规范串，另有 `tpl_raw_seq_sha256`。`source_digest` 取 CIF 文件 SHA-256，`mapping_digest` 取小端 int32 template_index 行原字节 SHA-256。
- `meta/deny.json` 列出全域禁用表，`meta/tpl_dates.json` 中缺失日期来源为 null。`pool/registry.json` 仅收初筛合格者，关联原表行号 `row`，含拒收原因 `reject`。作者链对应 entity_poly 的 pdbx_strand_id，核对原串，首模型按 auth_asym_id、label_entity_id、唯一 label_asym_id 和 label_seq_id 取观测。占有率须正。非空 altloc 中按残基选平均占有率最高者，并列取字典序，同一构象共享空 alt。未知模板位六点全屏蔽。`pool/observed.npy` 仅供独立比对，顺序 P、C4′、C1′、N9/N1、O5′、C3′，未观测位置为 NaN，最终包严格清零并给逐原子掩码。
- `eligibility_ledger` 指向逐键资格和提名账本。各键独立过滤全部原表，保留逐行拒绝码、排序证据与四路映射。全量审计前以交付清单为准。

## 审计入口

`eligibility_ledger/<key>.json` 逐键明示 `eligible_rows`（从原始 12,840 行仅按日期、禁用、自身、长度判断）、`retrieval_rows`（再去异常字符与缺实测的行）、`nominations, normalization, medoid, scored, top`。这四个中间阶段按两档拼接列出，计算各自独立。`std_le95, high_id` 是各自的候选名单，按提名顺序。`top` 是最终入包顺序。所有行号均指向 `meta/input_pool.json` 的原始 0 基行。分档重排使用在隔离开发集固定的尺度，全局推理无需混合候选估计均值或方差。

`evidence/<key>.npz` 由账本和条目双重绑定。无 pickle。`reasons` 为 12,840 行的按位或拒绝码，1 全域禁用，2 晚于总上限，4 长于 738，8 未授权字母，16 同 PDB，32 晚于本查询日期门槛，64 超长比，128 在 CIF 登记时实测不足。`eligible_rows` 仅排除按位与 119 非零者，`retrieval_rows` 仅收总码为零者。

- 按 `retrieval_rows` 对齐的数组包括 `components` 三列（NW 归一分、RiNALMo 池化相似度、Rfam 支持率），`retrieval` 是逐条提名分，`pair_map` 是每条最终 PairC2F 映射，`n_aligned,n_match,n_direct,n_usable,tier,retrieval_rank,decision` 保存全部分层证据。tier 的 0、1、2 依次是无配对、标准、高同源。拒绝代码 decision 为 0 已入包，1 无配对，2 少于两个可用位置，3 同档 PDB 重复，4 同档规范串重复，5 已满 20，6 已重排但未进入前 8/4，7 高档与选中标准档重复 PDB。
- 按 `nominated_rows` 对齐的数组有 `nominated_tier,nominated_rank,feature_values,scores,four_maps,raw_cos`。15 列按 `reranker_refit/pairridge.json` 的 keys 顺序。`four_maps` 按 NW、RiNALMo、软 PP、PairC2F 排列，`raw_cos` 是最终配对逐位原始余弦，缺口存零。`map_support` 对含中心在内的截断 ±2 窗口，所有位置以非缺口索引相等才计数，分母为窗口宽度乘 4。即使窗口中心为缺口也保留窗口支持率，缺口自身的 cos_conf 与 align_conf 为零。`selected_rows` 即实际写入顺序。
- 每档按提名分降序和原行号升序处理，最多保留 20 个不同 PDB 和不同规范串。先独立标准档，然后高档排除已选标准 PDB。每档按 PairRidge 分降序，精确并列时维持提名顺序。高档不能挤占标准档或进入标准档 medoid。最终排名以双精度打分，盘上标量另降为 float32。
