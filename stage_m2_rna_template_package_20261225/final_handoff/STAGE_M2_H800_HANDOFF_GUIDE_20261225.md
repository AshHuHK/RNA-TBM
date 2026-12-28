# Stage M2：严格时间安全 RNA 模板包与 H800 `OmniV2-MSA` 即插即用接入交付手册（2026-12-25）

- **交付根目录**：`/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_rna_tpl_m2_20261225/`
- **协作与验收状态**：AGY（统筹/规格冻结/总审）+ Codex #1（GPU 0，Step 1 模板包生产）+ Codex #2（GPU 1，Step 2 桥接代码实现与全量独立审计）
  - **独立 SHA-256 验签**：Step 1 **`6,089 / 6,089`** + Step 2 **`77 / 77`** = **`6,166 / 6,166` 项 100% PASS**
  - **全量功能与零泄露验收**：CPU `A01–A10` **`10 / 10` PASS**（拦截 63 反例）｜ 真实 4090 GPU `B01–B07` **`7 / 7` PASS** ｜ Step 1 真包独立重算 `C.1–C.4` **`100% PASS`**（回读 3,633 个原始 mmCIF、复算 8,801 条命中与 20,685 条提名，拦截 9/9 篡改反例）
  - **诚实边界**：本节点完成的是 **数据生产 + 接口实现 + 零退化/零泄露/梯度/显存实机验收**；正式 H800 `Stage1G` 完整训练与 `Dev30_CLEAN` / `M1b_RNP_Dev` 效果门（Section D）待 H800 执行，本手册**不提前宣称任何预测精度提升**。

---

## 一、核心交付清单与信任锚点（SHA-256）

| 模块 | 文件路径（相对 `work_rna_tpl_m2_20261225/`） | SHA-256 | 说明 |
|---|---|---|---|
| **冻结规格** | `M2_FROZEN_SPEC_v1.md` | `88e92019a010d9034312550358a30e1be194ade49c61cd65383311b1ea0a3133` | 三方冻结统一契约（`m2_v1`） |
| **Step 1 主清单** | `step1_pool_and_t3/m2_manifest.json` | `51cd40c3cdc555b78384c8027bd3a8926220c1600310a4801f35bb52a43ffd60` | 964 键 / 1,237 副本 / 790 样本总入口（**H800 运行必传 `--manifest-sha`**） |
| **Step 1 便携包** | `step1_pool_and_t3/M2_STEP1_m2_v1.tar.gz` | `f78e69fe2033ae7ebe0fc84af0f4faace6d88bd6fe0d843e4dc562f64b909140` | `97.3 MB`（2,940 成员含 `M2_RUNTIME.sha256`） |
| **Step 1 重拟合权重** | `step1_pool_and_t3/reranker_refit/LOCKED.json` | `591d7361fbc06eb741858d206adf94937aa9f7647910de48c4a288433603911f` | 与全部 5 组及禁用集 **0 PDB 交集**的 15 维 PairRidge |
| **Step 2 桥接库** | `step2_bridge_and_audit/rna_template_bridge.py` | `9ea994cac548f9c60a6d9d0f0b5298f3e1397e1367f4ed528d188edae1ba43d3` | `RNATemplateBridge`（`tri_wrapper` & `pair_conv`）+ 共享前向 + fail-closed 加载器 |
| **H800 训练入口** | `step2_bridge_and_audit/stage1g_omniv2_msa_tpl_train.py` | `a621112b2cf45dbf8bbb6daf8c610574c813b176d1232c4b60bfed8ceb85de85` | 支持 `bridge_only`（默认）与 `joint`，含 `2×2` 独立 Dropout 与空微批跳过 |
| **H800 四臂评测** | `step2_bridge_and_audit/m2_rna_tpl_eval.py` | `91a7c8034594a67d93a45388df7ed9b5c883bfd8d8785333ed97f274e7817286` | 纯 RNA 四臂（`A1/M/A1+T/M+T`）与 RNP 两臂（`M/M+T`）共享 Tape 配对评测 |
| **独立审计器** | `step2_bridge_and_audit/audit_step1_pack.py` | `a1cf655271b4e13d560a4b478af877775a106bc67698d3174bc89ed70752544e` | 不依赖生产代码，独立复算全部 964 键与 8,801 条命中 |
| **验收总回执** | `step2_bridge_and_audit/M2_AB_RESULTS.json` | `25047178bfdf384f591e2b1e2b6577840bb595804dad40e832764b798ca9b70d` | `A10/10 + B7/7 + C4/4` 完整结构化实测回执 |
| **基座与 M1a 锚点** | `protenix-v2.pt` / `OmniV2_MSA_M1a_DepthGate/ckpt_best_ema.pt` | `8f931f97...` / `4b3830da...` | 严格 `<=2021-09-30` 官方 v2 底座与 M1a step 400 EMA |

---

## 二、Step 1 模板包核心统计与零泄露证明

### 1. 五大 H800 活跃集合全覆盖（零空键）

| 集合 | 样本数 | RNA 副本 | 组内去重键 | `std_le95` 满 8 键 | `std_le95` 总条数 | `high_id` 键 / 条数 | 运行时 Top-4 有效有序对 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Stage1C_Train` | 577 | 940 | 770 | 765 | 6,136 | 350 / 868 | 2,488,466 |
| `Stage1C_Dev36` | 36 | 50 | 44 | 43 | 349 | 15 / 34 | 219,656 |
| `M1b_RNP_Train` | 76 | 108 | 89 | 89 | 712 | 41 / 109 | 117,212 |
| `M1b_RNP_Dev` | 30 | 44 | 31 | 31 | 248 | 21 / 64 | 18,590 |
| `Sealed71_Inputs`（无真值输入） | 71 | 95 | 67 | 67 | 536 | 37 / 106 | 324,552 |
| **合计（去重）** | **790** | **1,237** | **964** | **958** | **7,685** | **441 / 1,116** | **3,168,476** |

- **高质量观测覆盖**：`std_le95` 实测 `C1'` 中位覆盖率 **`85.00%`**；全部 `8,801` 条命中含 `262,792` 个直接实测 `C1'` 位与 `262,791` 个有效右手行存标架（`P`: `257,464`，`O5'`: `5,251`，`C3'`: `76`）。
- **RNP 精细对齐**：`106/106` 冻结装配、`152/152` RNP 副本 `index_sha256` 全过；`36` 个含多 token 修饰残基的副本共 `48` 个拆分残基全部定位到**唯一中心 `C1'` 代表 token**，彻底杜绝重复加权。

### 2. 四道防泄露护城河（已由 Codex #2 独立复算通过）
1. **全局 + 逐查询 `Q-60d` 前置过滤**：从 `4,638` PDB / `12,840` 链池出发，先排除 `GLOBAL_RNA_DENY`（`5,272` PDB，含 `189` 两份禁用表、全部 `Dev36 / M1b_RNP_Dev / Sealed71` 与废弃条目）、自身 PDB 及 `tpl_date > min(2021-09-30, query_date - 60d)`，再进行检索、提名、归一化、medoid 和排序；全部 `1,503,912` 条检索记录保留截断前资格账本。
2. **检索监督零 PDB 重叠重拟合**：摒弃历史重叠 `Dev36 (18 PDB)` 的旧 `T5b` 权重，在排除全部五组与禁用集后的早期池独立重拟合 15 维线性 PairRidge（开发 `60` / 网格 `448` / 拟合 `611` PDB，与五组及禁用集 **PDB 交集全部为 `0`**；独立复算最大系数差 `1.04e-16`）。*(透明声明：跨 PDB 存在 8 条相同规范串，仅声明 PDB 级隔离；`TS14k temporal` 全局截止 `2021-09-30`，`RiNALMo` 与 `Rfam` 作为序列级先验单列披露。)*
3. **双分层严格隔离**：`std_le95`（精确整数检验 `20*n_match <= 19*n_aligned` 且非同规范串，训练唯一可见）与 `high_id`（推理敏感性对照）完全独立生成；经 481 键全部 4,243 条 `high_id` 扰动检验，标准档提名/映射/得分/排名 100% 不变。*(解释提醒：`high_id` 中有 `678/1,116` 条对齐覆盖不足 50%，仅作高对齐同一性敏感性分析，不可直接等同全长近同源。)*
4. **独立 C 项原始 CIF 回读**：Codex #2 独立回读 3,633 个原始 mmCIF 的 `3,230,177` 个观测位、重算 `20,685` 条提名的四路对齐与 15 维特征（最大特征差 `5.96e-8`、标架差 `2.99e-8`），且拦截 `9/9` 篡改反例。*(数值注记：重算 `medoid_tm` 精确回放请固定 NumPy `1.26.4`，运行期训练/推理直接读取冻结排名不受影响。)*

---

## 三、Step 2 架构核心与 4090 实机验收汇总

### 1. 为什么这套架构能做到“零修改基座 + Step-0 逐字节等价”？
- **Post-MSA 残差注入点**：在实机探针（`B05`）中直接复现了 `MSAStack.eval()` 原位 `m +=` 导致的 `CopySlices` 反向报错；本设计保持原生蛋白模板（产出 `z_pre`）和 `v2.msa_module`（产出 `z_post`）原序冻结，`RNATemplateBridge` 以 `z_pre` 为条件计算同链 RNA 增量，**加在 `z_post` 之后、Pairformer 第 0 块之前**，8 组 checkpoint 开关梯度对照相对 L2 误差 **`0.0`**！
- **原生 111 列严格对齐**：`dgram(39) | D(1) | aa_j(32) | aa_i(32) | uv(3) | U(1) | align_conf_i*align_conf_j(1) | seq_id(1) | cov(1)`（特别对齐 `Protenix_v3` **`j` 在 `i` 前**的真实拼接次序！），前 108 列热启复制 `v2.template_embedder.linear_no_bias_a`，末 3 列零初始化。
- **可辨识 3 维门控 + `SiLU` 零头**：门控输入 `[n_cycle/10, chain_tpl_quality, depth_feat]`（剔除末轮恒为 1 不可辨识的 `cyc_frac`），初值 `1.0`；`W0 (64→256, bias=False)` 严格全零初始化，空模板直接短路返回 `z_post` 原对象。
- **双模式同接口**：
  - `mode="tri_wrapper"`（主推，**`23,492` 可训练参数**）：借用冻结 2 层 `v2.template_embedder.pairformer_stack (c=64)`，在 `3qjj (255 tok, K=4)` 上单步前/反向耗时 `52.84 / 85.48 ms`，增量显存 `318.3 MiB`；`369 nt` 压力档 `67.35 / 96.19 ms`、`+1.38 GiB`。
  - `mode="pair_conv"`（对照，**`33,092` 可训练参数**）：原始链网格 2 层 3×3 深度可分离残差卷积，`3qjj` 前/反向 `10.42 / 6.12 ms`。

### 2. 4090 实机验收全表（`A01–A10` + `B01–B07`）
- **`A01–A10`（10/10 PASS）**：拦截 `63` 个反例；刚体不变性误差 `3.69e-7`；`24,000` 次抽样 `K=1/2/3/4` 均匀（`5,964 / 5,919 / 6,066 / 6,051`），共享残基遮挡 `14.989%`。
- **`B02`（Step-0 逐字节等价 PASS）**：真实 `protenix-v2.pt` + `OmniV2_MSA_M1a_DepthGate @400` 上 12 组主干 + 12 组完整解码（FP32 & BF16、纯 RNA & RNP、off/零头/空包/丢弃）**全部逐字节完全一致**，空路径调用 `0` 次。*(提示：双向确定性比对需开启 `CUBLAS_WORKSPACE_CONFIG=:4096:8` + deterministic algorithms。)*
- **`B03`（零串扰 PASS）**：RNP `3qjj` 完整保留 `555` 行联合 MSA 与真实蛋白模板，直接残差仅落位在 `12×12` 同链 RNA 块，蛋白与跨链区域严格 `0.00000000`。
- **`B04` & `B07`（梯度与闭环 PASS）**：首步仅 `W0` 非零梯度，第二步输入投影末三列与门控均收到有限非零梯度；冻结主体与 M1 字节不变；`5f5f` / `1xok` 真实损失闭环、`2a43` 四臂与 `3qjj` 两臂快照恢复及反序等价全部通过。

---

## 四、H800 一键启动命令（直接复制运行）

### 1. 复核交付物完整性（约 15 秒）
```bash
M2=/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_rna_tpl_m2_20261225
(cd "$M2/step1_pool_and_t3" && sha256sum --quiet -c M2_RUNTIME.sha256 && echo "Step1 runtime 2939/2939 OK")
(cd "$M2/step2_bridge_and_audit" && sha256sum --quiet -c STEP2_SHA256SUMS && echo "Step2 77/77 OK")
```

### 2. H800 启动 Stage M2 训练（默认从 `OmniV2_MSA_M1a_DepthGate` 热启 `bridge_only`）
```bash
export CUDA_VISIBLE_DEVICES=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8 NVIDIA_TF32_OVERRIDE=0 LAYERNORM_TYPE=torch
export PROTENIX_ROOT_DIR=/inspire/ssd/project/sais-bio/public/xiangwenkai
export M2=/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_rna_tpl_m2_20261225
export STEP1="$M2/step1_pool_and_t3"
export STEP2="$M2/step2_bridge_and_audit"
export F189=/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/group_sync_20261218/work_codex2/m1b_frozen_manifest_189
export OM=/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_protenix_v2_rna_20261224/omniv21_work
export PYTHONPATH="$STEP2:$PROTENIX_ROOT_DIR/Protenix_v3:$OM:$OM/..:$F189"
PY="$PROTENIX_ROOT_DIR/anaconda3/envs/protenix/bin/python"
PIN="51cd40c3cdc555b78384c8027bd3a8926220c1600310a4801f35bb52a43ffd60"

# 1) 主臂训练：tri_wrapper + bridge_only (400步，热启自 M1a；若换 M1b 传 --m1 <path> --m1-sha <sha>)
"$PY" -B "$STEP2/stage1g_omniv2_msa_tpl_train.py" \
  --pack "$STEP1" --manifest-sha "$PIN" \
  --mode tri_wrapper --training bridge_only \
  --steps 400 --output "$M2/h800_runs/M2_tri_bridge_only"

# 2) 对照消融：pair_conv (同数据/同随机流/同预算)
"$PY" -B "$STEP2/stage1g_omniv2_msa_tpl_train.py" \
  --pack "$STEP1" --manifest-sha "$PIN" \
  --mode pair_conv --training bridge_only \
  --steps 400 --output "$M2/h800_runs/M2_conv_bridge_only"

# 3) 四臂配对验证（Dev36 / Dev30_CLEAN: A1 / M / A1+T / M+T + M1b_RNP_Dev: M / M+T）
CKPT="$M2/h800_runs/M2_tri_bridge_only/step000400.pt"
CKPT_SHA=$(sha256sum "$CKPT" | awk '{print $1}')
"$PY" -B "$STEP2/m2_rna_tpl_eval.py" \
  --pack "$STEP1" --manifest-sha "$PIN" \
  --mode tri_wrapper --checkpoint "$CKPT" --checkpoint-sha "$CKPT_SHA" \
  --rnp-dev all --output "$M2/h800_runs/M2_tri_eval_step400"
```

### 3. H800 效果判定门（Section D）
- **主指标**：`Dev30_CLEAN` 上 `M+T − M` 的原生排序 Rank-1 RMSD（PDB 整簇配对 bootstrap 10,000 次，要求 95% CI 上界 `< 0` 才可主张显著增益）；
- **辅助指标**：`A1+T − A1` 及交互项 `(M+T − M) − (A1+T − A1)`，同时要求 `A1`、`M` 与 `M1b_RNP_Dev` 蛋白基线零退化；
- **进阶扩展**：若 `bridge_only` 验证为正增益，再按同入口开 `--training joint` 与 `--rnp-mix-prob`（混采 `M1b_RNP_Train`）以及推理期两阶段 `Pass-1 → 3D Fold-Space T3 → Pass-2 + Hpolish`！
