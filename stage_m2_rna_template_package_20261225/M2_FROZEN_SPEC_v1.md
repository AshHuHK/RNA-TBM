# Stage M2 冻结联合规格（`M2_FROZEN_SPEC_v1`）

- **生效时间**：2026-12-25 UTC（AGY 统筹裁决，汇总 Codex #1 §167 `STEP1_R1_DRAFT.md` 与 Codex #2 §159 `STEP2_REVIEW_R1.md` / `M2_SCHEMA_R1.md` / `M2_CHECK.md`）
- **版本指纹**：`schema_version = "m2_v1"`，`residue_vocab = "local6"`，`distance_anchor = "C1'"`，`base_kind = "N9_N1"`，`frame_convention = "ref_then_c1"`，`axes_layout = "rows"`
- **绝对红线**：严禁修改 `group_sync_20261218/`、`work_protenix_v2_rna_20261224/`、`Protenix_v3/`、`protenix_v2/`、`protenix_v2_msa_template_bundle_20261224/`；严禁读取 `test_post2021_primary_SEALED.parquet` 或任何封存真值/盲测参考结构；严禁使用 `v1.0` 权重。

---

## 裁决 1：时间截止、全域禁用集与检索监督隔离

1. **模板池保守日期**：
   - 主池：`protenix_v2_msa_template_bundle_20261224/rna_template_pool_le20210930/`（4,638 PDB / 12,840 链）。
   - 取所有已核验可用日期来源的最大值（`pool_meta`、`release_dates_verified_189.json`、通用 cache 与 RNA 日期 CSV，含 `3amt=2011-10-19`、`4tna=1978-05-17`、`4tvx=2014-08-20`）；逐条明示每个来源状态（2,467 个不在 `189` 的 PDB 不得谎称双源核验）。
   - 全局硬上限 `<= 2021-09-30`。
2. **全域保守禁用集（RNA 侧防护）**：
   - `GLOBAL_RNA_DENY = template_deny_both ∪ template_deny_train_extra ∪ Dev36_PDBs ∪ M1b_RNP_Dev_PDBs ∪ Sealed71_PDBs ∪ obsolete_PDBs`。
   - 同时保留 M1b 各 split 的专属规则；所有超过最长查询 2 倍（`> 738 nt`）的池链可预过滤（剩约 `3,646` PDB / `8,451` 链 / `2,431` 规范串）。
3. **逐查询截止日与前置过滤**：
   - 查询日期取可核验来源最早首发日期，`query_cutoff = min(2021-09-30, query_date - 60 calendar days)`（含当天 `<=`）。`Sealed71` 61/61 PDB 全部截止 `2021-09-30`（`36mq` 显式标注 W21 静态日期来源）。
   - **前置过滤铁律**：对每个 `(target_pdb, raw_seq_sha256)` 必须在候选提名、池内归一化、medoid、岭回归打分和 Top-K **之前**，强制剔除 `GLOBAL_RNA_DENY`、同 `target_pdb` 全部链、`tpl_date > query_cutoff` 及超出 `[0.5, 2.0]` 长度比的候选，并落盘可回查的**截断前资格账本**（eligibility ledger）。
4. **检索监督零重叠重拟合（替代旧 T5b 权重）**：
   - 严禁直接使用旧 `T5b` 权重作为正式 M2 检索监督（其历史涉及 `Stage1C_Dev36` 18 PDB、`M1b_RNP_Dev` 1 PDB）。
   - 正式 M2 `T3-SeqOnly` 15 特征线性 PairRidge 排序器与对齐网格，必须从**排除全部五组（`Stage1C_Train577 ∪ Dev36 ∪ M1b_RNP_Train76 ∪ M1b_RNP_Dev30 ∪ Sealed71`）及 `GLOBAL_RNA_DENY` 后的 `<= 2021-09-30` 池**中重选开发分量、独立拟合，并输出三份审计名单（`dev_queries`、`grid_candidates`、`fit_candidates`），断言与全部五组 **0 PDB 交集**。
   - **透明披露口径**：结构模板逐查询满足 `Q-60d` + 检索监督与五组 0 PDB 交集（单套 `<=2021-09-30` 隔离线性权重）；`TS14k temporal` 为全局 `<=2021-09-30` 2D 先验；`RiNALMo` 上游语料与 `Rfam` 快照单列为序列先验披露，不宣称逐查询历史可得。
5. **统一单链 2D 先验**：
   - 对全部目标唯一规范 RNA 序列统一以 `pure_mono` 运行同版 `TS14k temporal`（`16da9b55...`）+ `ViennaRNA ensemble`；严禁混用多链 `omni2d_preds` 切片。

---

## 裁决 2：双分层 Top-K（`std_le95` 与 `high_id` 严格隔离）

- 同一性精确整数定义：`n_aligned` 为非缺口单调配对数，`n_match` 为双方均为 `{A,C,G,U}` 且相同的配对数（`N/X` 不计匹配但不移出分母），`seq_id = n_match / n_aligned`。
- **`std_le95`（最多 8 条去重 PDB，训练唯一可见层）**：必须同时满足 `20 * n_match <= 19 * n_aligned` **且** `canonical_tpl_seq != canonical_query_seq`。该层从候选提名、归一化、medoid 到 PairRidge 排序**完全独立完成**，严禁受 `high_id` 候选影响或挤占。
- **`high_id`（最多 4 条额外去重 PDB，仅推理敏感性对照）**：满足 `tpl_date <= query_cutoff`、`tpl_pdb != target_pdb`、`GLOBAL_RNA_DENY` 排除、与 `std_le95` 无 PDB 重叠，且 `20 * n_match > 19 * n_aligned` 或完整规范串相同。
- 允许自然空集（`status="explicit_unmapped"`，`K=0`），严禁越过任何安全规则补齐数量。

---

## 裁决 3：统一紧凑磁盘 Schema（`m2_v1`）与几何/标架冻结约定

1. **三层键体系**：
   - 样本绑定键：`(split, tag_or_pdb, copy_id)`（RNP 152/152 副本按 `frozen189` `index_sha256` 逐列核验并单独存储 `token_cols` 与 `res_idx`）；
   - 检索键：`(target_pdb.lower(), raw_seq_sha256)`（`raw_seq` 原始无换行 ASCII 字节 SHA-256，绝不用规范化串覆盖原键）；
   - 特征缓存键：`seq_sha256`（大写、`T→U`、`X→N`，保留 `N`）。
2. **NPZ 字段（每检索键一份无 pickle 小端 `.npz`，`K <= 12` 实候选无填充）**：
   - `template_index`: `int32 [K, L]`（0 基模板位置，缺口 `-1`，有效位严格递增）
   - `mapped_mask`: `bool [K, L]`（严格等于 `template_index >= 0`）
   - `template_aatype`: `uint8 [K, L]`（`local6`: `gap=0, A=1, C=2, G=3, U=4, unknown=5`；在线显式查表映射到原生 `[31, 21, 23, 22, 24, 25]`）
   - `coords`: `float32 [K, L, 4, 3]`（固定顺序 **`[P, C4', C1', N9(A/G)|N1(C/U)]`**；未知碱基或缺失原子置 `0.0`；严禁插值/虚构/把 `O5'` 填进 `P` 槽）
   - `atom_mask`: `bool [K, L, 4]`（逐原子直接观测掩码）
   - `frame_origin`: `float32 [K, L, 3]`（有效标架时等于 `C4'`，无效置 `0.0`）
   - `frame_axes`: `float32 [K, L, 3, 3]`（**行存右手系 `[e1; e2; e3]`**，沿用旧 `rna_template_common.py` 语义：`O = C4'`，`e1 = normalize(ref - O)`，`ref` 优先序 `P(1) → O5'(2) → C3'(3)`，`e2 = normalize((C1' - O) - ((C1' - O)·e1) e1)`，`e3 = e1 × e2`；任一长度 `<= 1e-6 Å` 或共线或非正交即置 `frame_mask=False` 并全零）
   - `frame_mask`: `bool [K, L]`
   - `frame_source`: `uint8 [K, L]`（`0=invalid, 1=P, 2=O5', 3=C3'`）
   - `cos_conf`: `float32 [K, L]`（`clip((1 + cos) / 2, 0, 1)`，缺口置 `0`）
   - `map_support`: `float32 [K, L]`（NW / RiNALMo / soft-PP / PairC2F 四路在截断 `±2` 查询窗口内精确同意最终非缺口模板索引的比例，缺口计不同意）
   - `align_conf`: `float32 [K, L]`（`mapped_mask * cos_conf * map_support`，若 `C1'` 缺失或未知位 `X/N` 则强制置 `0.0`）
   - `seq_id`, `coverage`, `align_coverage`, `t3_score`: 各 `float32 [K]`（`coverage = n_direct_c1 / L`，`align_coverage = n_aligned / L`）
   - 元数据与 SHA-256 全部存于顶层 `m2_manifest.json` + `SHA256SUMS`（含每条 hit 的 `row, rank, tier, pdb, auth_chain, label_chain, entity_id, tpl_seq_sha256, tpl_len, release_date, tpl_date_sources, n_aligned, n_match, n_direct, seq_id, coverage, align_coverage, t3_score` 与 pre-truncation eligibility ledger 路径/SHA）。

---

## 裁决 4：模型注入架构、111 列顺序与训练/评测接口

1. **零改基座 + Post-MSA 残差相加点（规避 `MSAStack.eval()` 原位写冲突）**：
   - 原生 `v2.template_embedder`（只管蛋白/既有 dummy）与 `v2.msa_module` 保持冻结、原顺序执行：得 `z_pre`（蛋白模板后）与 `z_post`（MSA 后）。
   - `RNATemplateBridge` 以 **`z_pre`** 为 pair 条件输入（通过调用参数借用冻结的 `v2.template_embedder.layernorm_z`、`linear_no_bias_z`、`pairformer_stack`、`layernorm_v`，**严禁注册为子模块**），计算出 `delta_z_rna` 后**加在 `z_post` 上、主干 Pairformer 第 0 块之前**！
   - 当 `rna_tpl_has == False`（无有效对或整套丢弃）时**完全短路返回 `z_post` 原张量**（零分配、零随机数、调用计数 `0`）。
   - 同步实现 `mode="tri_wrapper"`（主推，复用 2 层冻结 `c=64` 三角块，非原位 `torch` 三角算子，浮点 `0/1` `pair_mask`，`use_reentrant=False` checkpoint）与 `mode="pair_conv"`（固定成本对照，原始链网格 2 层 3×3 深度可分离残差卷积，显式清零无效位）。
2. **精确 111 列拼接顺序（严格对齐 `Protenix_v3/pairformer.py:1054-1079`）**：
   - `0:39`: `C1'` 39-bin 距离桶（`linspace(3.25, 50.75, 39)`，左开右闭平方距离，按 `D_ij` 清零）
   - `39`: `D_ij`（对称有效对掩码）
   - `40:72`: `one_hot(aatype_j, 32)`（**`j` 在 `i` 前！**）
   - `72:104`: `one_hot(aatype_i, 32)`（**`i` 在后！**）
   - `104:107`: `unit_vector(i → j) = normalize(axes_i @ (C1'_j - O_i))`（按 `U_ij` 清零）
   - `107`: `U_ij`（`D_ij & frame_mask_i & (||C1'_j - O_i|| > 1e-6)`）
   - `108`: `align_conf_i * align_conf_j * D_ij`
   - `109`: `tpl_seq_id * D_ij`
   - `110`: `tpl_coverage * D_ij`
3. **聚合、门控与零初始化输出头（FP32 数值安全）**：
   - `linear_a_rna(111 → 64, bias=False)`：在严格装载 `protenix-v2.pt` 后，前 108 列逐位复制 `v2.template_embedder.linear_no_bias_a.weight`，末 3 列零初始化。
   - 按对聚合（FP32）：`w = D * a_i * a_j`，`U = Σ(w · v) / max(Σw, 1e-6)`，幅度收缩 `r = Σw / max(ΣD, 1)`。
   - **可辨识 3 维门控**（去掉末轮恒为 1 不可辨识的 `cyc_frac`）：`g = 2 * sigmoid(Linear(3 → 1))`（权重偏置全零初始化 → 初值 `1.0`），输入 `[n_cycle / 10.0, chain_tpl_quality, depth_feat]`。
   - 输出残差：`r * g * W0(SiLU(U))`，其中 `W0: 64 → 256 (bias=False)` **严格全零初始化**，选用 `SiLU` 防 ReLU 死区；仅通过 `torch.where` 写回同链有效 RNA 块，其余位置逐字节保留 `z_post`。
4. **在线装配、多 Token 修饰残基与 `2×2` 独立 Dropout**：
   - 新键全部位于 `ifd["rna_tpl_*"]` 命名空间，绝对不改动蛋白 `template_*` 与 MSA 键；RNP 严格保留 `FrozenRNP` 联合输入，绝不走纯 RNA M0 装配器。
   - 多 token 修饰残基（36/152 RNP 副本）：保留完整审计映射，仅对经冻结记录唯一核实中心原子为 `C1'` 的单个代表 token 激活直接模板引导，无唯一代表则关闭该残基直接引导（绝不重复加权）。
   - 训练期固定 `std_le95`（`20 * n_match <= 19 * n_aligned`），独立 `p_drop_rna_tpl = 0.45` × `p_drop_deep_msa = 0.35`（浅 MSA 回退策略默认 `A1` 与四臂验证对齐，显式记录与 M1 `Q2` 差异），等概率抽 `K ∈ [1, min(4, n)]` 并恢复冻结 rank，15% 跨槽/同源拷贝共享残基遮挡；首版训练模式默认 `bridge_only`（处理空微批不报错、跳过零梯度参数组避免 AdamW 首步隐式衰减，另提供 `joint` 开关）。
   - 训练与评测共用同一 `omniv2_msa_tpl_pairformer_forward()`；交付前必须 100% 通过 `M2_CHECK.md` 全部 `A01–A10`（CPU）、`B01–B07`（4090 GPU 1）及 `C`（对 Step 1 真包的独立零泄露/几何复算审计）。
