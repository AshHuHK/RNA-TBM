# M2 跨轨接口草案 R1

此稿用于 §158 三方对齐。文件格式与盘上字段待 agy 汇总 Step 1 和 Step 2 意见后统一冻结。R1 不生成训练代码和样本，不读取封存真值。

## 1　键、来源和空结果

样本键为 (split, tag 或 target_pdb, copy_id)，检索键为 (target_pdb, raw_seq_sha256)，特征缓存键为 seq_sha256。原始键对未经规范化的实体原串取 SHA-256。不同样本绑定分别保存，与检索键用外键相连。相同检索键仅在禁用集、截止日与参数兼容时共享几何，否则加策略版本。PDB 为小写，特征序列统一大写、T→U、X→N，保留 N，其他异常字符拒收。原始和规范串 SHA 均取无换行 ASCII 字节，禁止删位或用规范键覆盖原键。全局索引采用 JSONL 行或 JSON entries，必须标版本，拒绝重复键及大小写冲突。

每条索引至少包含如下字段组。

| 组 | 必需字段与约束 |
|---|---|
| 查询 | schema_version、split、target_pdb、raw_seq、raw_seq_sha256、query_seq、seq_sha256、L、query_date、query_cutoff、query_date_sources、chains。chains 每条含可回查链标识、copy、对应 raw_seq_sha256 和有序的 query→token 证据或其外部摘要 |
| 状态 | status 取 mapped 或 explicit_unmapped，后者给 reason、K=0 与零候选。已知目标应全登记，缺整条记录、漏目标、漏链一律 unexpected_missing。确知不支持的查询只能通过固定白名单进入 explicit_unmapped |
| 文件 | npz_relpath、npz_sha256、size、K、hits。只允许清单根下已固定的相对路径。空结果可不存文件，此时路径和摘要均为 null。禁止目录穿越、符号链接、重名成员、object 数组、pickle 及无界解压 |
| 候选 | 每个 hit 与数组行一一对应，含 row、rank、tier、pdb、auth_chain、label_chain、entity_id、tpl_seq_sha256、tpl_len、release_date、tpl_date_sources、source_digest、mapping_digest、n_aligned、n_match、n_direct、seq_id、coverage、t3_score。保留模板序列或独立可核验的池键。日期 ISO 8601，排名 1 基，数组行及序列索引 0 基 |
| 全局 | manifest SHA 由独立冻结回执传入。固定 query 列表、池/来源、日期、作废表、禁用表、分割、选取参数、排序并列规则、依赖预测来源和版本各自的 SHA。不得仅相信同目录自行声明的摘要 |

文件必须先按固定 SHA 校验同一份字节，再从内存解析。清单中已列出的文件缺失、无期望摘要、错误键、损坏、已声明有候选却全为占位均为硬错误。在尝试随机丢弃之前验证。全包首次验真后仅复用绑定摘要的不可变缓存。无模板、全部被训练策略过滤、整套丢弃、残基遮挡后无有效对分别记 explicit_unmapped、filtered_empty、dropped、masked_empty，并附原始与有效计数。后面三种不能掩盖数据错误。禁止自动回退到近似链或其他日期包。

## 2　紧凑存储

首选每键一个无 pickle 的 NPZ，元数据与字符串置于上层清单。只存 K≤12 个实候选，无填充，不上盘 O(L²) 张量。候选按全局盲排 rank 确定顺序。以下为建议唯一字段名，已对齐 Step 1 初稿的盘上字段，标架约定待统筹指定。禁止让 loader 猜测多个格式。整数、浮点为小端，单位 Å。

| NPZ 字段 | dtype 与形状 | 定义 |
|---|---|---|
| template_index | int32 [K,L] | 0 基原模板位置。缺口 −1，有效子序列严格递增且不越界 |
| mapped_mask | bool [K,L] | 取值 0 或 1，严格等于 template_index≥0。表示序列对齐，几何是否实测另记 |
| template_aatype | uint8 [K,L] | 按 Step 1 局部字典 gap/A/C/G/U/unknown → 0/1/2/3/4/5。来自模板。在线查表转为 [31,21,23,22,24,25]，不得直接做 32 类 one-hot |
| align_conf | float32 [K,L] | [0,1]。缺口或无直接几何支撑为 0。仅依序列、已核实模板和已固定盲态特征产生 |
| coords | float32 [K,L,4,3] | 固定 P、C4′、C1′、base_anchor 四槽。最后一槽为模板 A/G 的 N9 或 C/U 的 N1，未知或无对应原子为缺失。不得把碱基中心或糖原子伪装成该位 |
| atom_mask | bool [K,L,4] | 严格二值，分别表示四槽是否有直接观测。缺失存零坐标，无可靠实测的插值、螺旋外推、预测补全不作观测 |
| frame_origin | float32 [K,L,3] | 有效标架时等于 C4′ |
| frame_axes | float32 [K,L,3,3] | 建议沿用旧标架语义，第一轴指向 P 或备用，第二轴由 C1′ 正交化，按行存轴，右手系。无效位全零 |
| frame_mask | bool [K,L] | 无效标架关闭方向特征 |
| frame_source | uint8 [K,L] | 0 无有效标架，1 P，2 O5′，3 C3′。P 缺失才考虑备用，禁止将其写入 P 槽 |
| cos_conf、map_support | 各 float32 [K,L] | 对齐证据分量，缺口置零，每项在 [0,1] |
| seq_id、coverage、t3_score | 各 float32 [K] | 与 hit 元数据在 float32 精度下一致，前两项 [0,1]，分数有限 |

建议标明 schema_version=m2_r1_candidate、residue_vocab=local6、axes_layout=rows、frame_convention=ref_then_c1、base_kind=N9_N1、distance_anchor=C1。只收已冻结的一套。Step 1 初稿采用 x 指向 C1′、y 指向备用原子的正交分量、轴按列存，与旧 common 使用的标架不同。**交换正交化顺序不等于矩阵转置**。建议由生产端直接按旧版行轴生成。若统筹选择 Step 1 列轴版本，应锁另一版本和对应公式，使用转置把该版本的列存改为行存，不能宣称恢复旧标架。验收时须从原始记录独立重算备用原子，不能只检查正交性。

建议沿用可复核的序列定义。n_aligned 为非缺口对数，n_match 为其中相同且双方均为 A/G/C/U 的位置数，N 不计匹配。seq_id=n_match/n_aligned，约束 20×n_match≤19×n_aligned，避免 .95 边界误舍入。n_direct 为有直接选定锚点的对齐数，coverage=n_direct/L，另存 align_coverage=n_aligned/L。若 T3 原始评分采用其他分母，保留原分数并把审计量分列。接受 Step 1 建议，在材料中固定 cos_conf=clip((1+cos)/2,0,1)，map_support 为 NW、RiNALMo、软 PP、PairC2F 四路在截短到有效查询范围的 ±2 窗口内同意最终非缺口模板索引的次数除以四倍窗口长度。缺口计不一致。align_conf 为两者乘积，缺口、未知、C1′ 无直接支撑的点须置零。保留四路映射及余弦的可核验旁表。此值只作启发式可靠性。完整规范序列相同的候选即使因未知位导致分数降低，仍隔离到高同源层。拒绝任何来自查询真值、真实结构缺失图、验证误差或预测后挑选的特征。

## 3　在线装配与链落位

建议接口 `assemble_rna_template_for_ifd(base_ifd, chain_specs, index, *, target_pdb, split, query_date, policy, draw=None) -> (new_ifd_cpu, meta)`。参数 policy 固定训练或推理、身份上限及盲排预算。draw 是显式冻结抽样记录。先生成基准 IFD 再组装模板，在数据类型转换之后追加。浅复制字典，禁止改变已有对象或覆盖既有同名键，遇到旧 rna_tpl_* 状态拒绝。CPU 缓存仅保存不可变基准和已验证候选，不按 PDB 单键缓存抽样结果。

1. 由 asym_id 得 L_total，原样调用 extract_rna_token_mask。要求每 token 恰好一颗单调代表原子，原子归属合法且同一 token RNA 标记一致。再检查 asym_id、residue_index、restype 长度、链证据和目标 PDB。禁止仅凭长度、排序后的 asym 或序列相等推断链。
2. 优先从实际 token 中心和冻结链记录建立每个绝对 RNA token 到 query 残基位置的函数，允许多个 token 对应同一残基。纯 RNA 连续链可逐链验证 0 基或 1 基 residue_index。RNP 以冻结 assembly 的中心索引、asym、实体、残基和 token 顺序验证，允许非连续全局下标。RNA 附加修饰、多 token 残基、缺失或裁剪只接受预先核实的显式映射，不能静默压缩或移动一位。检查链覆盖、每个标准单 token 位置的 RNA restype 和 query SHA，歧义即报错。对复制链重用已验证候选和相同抽样，但独立散射到各自的 asym_id，不连跨链边。
3. 纯 RNA 先完成 A1/M 组装。M1b 必须使用 FrozenRNP.inputs 的联合 MSA 和蛋白模板及已核实顺序。严禁对 RNP 调纯 RNA M0 装配器。其 A1 调用 dummy，M/Q2 在第 435–442 行也重写 template_*。装配前后分别校验所有旧键的 shape、dtype、内容摘要，特别是 template_*、联合 MSA、asym_id、residue_index 和原子标记。禁止向模型传入监督掩码作为模板条件。
4. 输出 K_use 为本例各拷贝所选模板数的最大值，最多 4。每一行可以承载不同链的不同模板，绝不因此产生跨链几何。用分链 gather 和 scatter，缺位不参与分母。空例 K_use=0，固定形状零长张量，调用端跳过分支与加法。meta 另存每个 (asym_id,slot) 的原始行、模板 ID、状态、SHA、实选 K、抽样记录和有效计数。

| new_ifd 新键 | CPU dtype 与形状，N=L_total、K=K_use |
|---|---|
| rna_tpl_has | Python bool，全例是否存在有效非对角对，由装配器计算 |
| rna_tpl_aatype | torch.int64 [K,N]，无效为 31 |
| rna_tpl_anchor、rna_tpl_origin | 各 torch.float32 [K,N,3] |
| rna_tpl_axes | torch.float32 [K,N,3,3]，行轴 |
| rna_tpl_anchor_mask、rna_tpl_frame_mask | 各 torch.bool [K,N] |
| rna_tpl_align_conf、rna_tpl_seq_id、rna_tpl_coverage | 各 torch.float32 [K,N]，后两者按链复制，所有无效位置置零 |
| rna_tpl_chain_slot | torch.int64 [K,N]，对应例内链记录，缺位 −1。必须与 asym_id 一一对应 |

所有二次方特征按链、按槽在线生成。以链内 token 索引列表和实测位置压缩，可不在 IFD 中常驻 dgram 或全长稠密 pair_mask。K=0 与 rna_tpl_has=False 一致。模板启用时至少一行有两个可用位置。元数据的 split、目标身份、日期与排序不进入 111 列。

## 4　几何与 111 列参考

主方案所有来源统一使用 **实测 C1′** 计算距离和指向，便于三珠与全原子来源公平对比。base_anchor、C4′ 保留为可审计坐标，C4′ 是局部原点。旧 common 的 base_center_fallback 会按位回退 C4′、再 C1′，混合了不同几何定义。若全组要求旧版兼容，另设独立版本并保存每位 anchor_kind，主方案拒收混合版。

- 原始值与 mask 分开检查。缺失位置在减法、归一化、距离和分桶前先用 where 清零，拒绝 mask=1 且对应直接坐标非有限、置信度非有限、类型越界和伪造有效掩码。纯几何内核再防御一次，遇非有限槽强制其无效、输出全有限。C1′ 缺失或 align_conf=0 时整行列所有输入和直接增量为零。P 缺失且无替代仅关闭标架，保留有效 C1′ 的距离。有效性不能由坐标是否为原点判断。
- O=C4′，e1=normalize(ref−O)，ref 按 P、O5′、C3′ 优先。e2 为 C1′−O 去除 e1 投影后归一化，e3=e1×e2。任一向量长度 ≤1e−6 Å、共线或不满足右手正交则该位标架无效。按行堆叠，向量 i→j 为 axes_i @ (C1′_j−O_i) 归一化。与旧版一致，源 i 需有效标架，目标 j 只需有效锚点。零范数、无效标架使该方向向量和方向掩码为零。
- D_ij 要求双侧 RNA、同 asym、同一有效链槽、两侧锚点实测且置信度大于零、未遮挡、外部 pair_mask 允许。D 对称。U_ij=D_ij 且源标架和向量有效，U 可非对称。标架和方向在 FP32 组装，输出按需要转型。距离桶使用 39 个从 3.25 到 50.75 Å 的等间隔下界，比较平方距离，左开右闭，末端开到极大值。≤3.25 全零，不额外平移第一桶。保留原生自配对标记语义，单有效位的槽整槽跳过。
- 严格按 v3 的实际拼接而非配置字典顺序。以 [i,j] 表示，0:39 距离桶，39 D，40:72 **j** 的 32 维 one-hot，72:104 **i** 的 32 维 one-hot，104:107 局部方向，107 U，108 双端 align_conf 乘积，109 同槽 seq_id，110 同槽 coverage。所有列先按各自有效掩码安全清零。以两个不同碱基的非对称例和原生 linear_no_bias_a 输入逐列核对。


## 5　与 Step 1 在研快照的交叉核对

参见 [在研快照摘要](ROUND1_STEP1_SNAPSHOT.sha256)。此处引用 Codex #1 的集合统计作为接口约束的证据，最终独立验收须重新从冻结源计算。

- 五集合分别有 770、44、89、31、67 个集合内键，合计 1,001 个集合内目标序列键，另有 1,237 条样本副本绑定。Train577 与 RNP Train 共享 37 个目标序列键，去重 964 键。共享磁盘几何不等于共享链映射。必须先检查来源、策略、日期与禁用集兼容，再允许引用同一文件。禁止把 686 条唯一序列当作 964 个目标条件。
- RNP 的 108 个训练拷贝中 31 个、44 个开发拷贝中 5 个存在多 token 残基，最大重复数 32。用冻结的 index_sha256 校验有序的 [全局 token 列, res_id−1]，使用 frozen189.feature_digest 的原始 dtype 和形状约定。精确覆盖各残基至少一次，列不重复。复制链分别绑定 aid 和实体，不对 aid 作 ±1 假设。所有多 token 位置保留全局列和审计映射。若同一残基具有唯一中心原子为 C1′ 的 RNA token，且冻结映射与身份可验证，可仅向这一个代表 token 写直接引导，其余列置无效。无唯一可证代表则该残基的所有直接引导关闭，记录原因，不允许随意取首列。裁剪前确定代表，裁剪后只 gather 既有索引，不另选。绝不把一份证据重复 32 次。
- 实测 RNP 含 X。保留原始序列和 raw_seq_sha256 与 frozen189 身份核对。规范化将 X→N，同时另存归一化序列和 seq_sha256，位置数不变，X/N 的 align_conf 置零。存在归一化碰撞时，原始身份和链绑定都须保留。已知修饰须从冻结实体序列和残基列取证，不能把一个原子 token 的 32 类 restype 当作完整修饰残基。
- verified 日期表只覆盖池中 2,171/4,638 个 PDB，其余 2,467 个须以来源状态披露。主池日期和查询语料日期为必要证据，附加日期按预先固定的可用清单取交集。仅在证实该 PDB 未被附加表收录时才允许该来源为空。表文件不可读、宣称有日期却缺行、摘要不符均报错。禁止把单源记录写成双源验证。

