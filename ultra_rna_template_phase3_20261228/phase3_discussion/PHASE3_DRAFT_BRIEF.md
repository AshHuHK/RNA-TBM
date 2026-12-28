# Ultra-RNA-Template Phase 3 讨论简报：统一优化入口（对标 `ultra_rmsa`）与 Phase 3 加速蓝图

> **讨论性质**：纯架构与方案收敛阶段（**严禁在讨论阶段执行重算、编译基准或修改任何 Phase 1/2 冻结产物**；允许只读代码审查与轻量文档/二进制元信息检查）。
> **反锚定要求**：Codex #1 与 Codex #2 必须独立给出判断，**禁止顺从 AGY 的草拟设想**；凡是认为不值得做、收益算不过来、语义有隐坑或与 `ultra_rmsa` 不应机械照搬的设计，请直接给反例、算带宽/耗时账并提出替代方案。

---

## 1. 本轮必读只读材料（均已落盘）

所有路径以 `/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_ultra_rna_template_20261228/` 为根：

1. **最新 `Ultra-RNA-MSA`（commit `336e8f4`，含 `ultra_rmsa/` 统一入口）**：
   - `ref_ultra_rna_msa_latest/README.md`、`pyproject.toml`
   - `ref_ultra_rna_msa_latest/ultra_rmsa/{__init__,cli,config,strict_engine,fast_engine,auto_engine,db_builder,ss_prior,utils}.py`
   - `ref_ultra_rna_msa_latest/tests/test_ultra_rmsa.py`
2. **新版 MSA 无损加速评估报告（`@Jou chun Chou`，2026-12-28）**：
   - `ref_msa_lossless_report/RNA MSA 搜索无损加速方案 – 方案.md`
3. **本机 Phase 2 已认证基线与独立审计**：
   - `ULTRA_RNA_TEMPLATE_PHASE2_FINAL_REPORT_20261228.md`
   - `phase2_exec/audit/AGY_INDEPENDENT_AUDIT_P2.json`
   - `phase2_exec/track2a_cuda_v2/TRACK2A_SUMMARY.md`
   - `phase2_exec/track2b_e2e_and_rfam/TRACK2B_SUMMARY.md`
4. **本机环境实测约束（已核实）**：
   - **本机 4090 服务器未安装 `riboseek`**（仅 H800 集群有）；本机拥有 `2× RTX 4090 (sm_89)`、Xeon AVX-512 CPU、`INFERNAL 1.1.5`（`/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/RF2NA/bin/{cmscan,cmalign,cmfetch,cmsearch}`）及 `Rfam.cm`（`311 MB`，`4,178` 模型，`Rfam.cm.i1f` 仅 **`39 MB`**）。
   - **硬合规红线不变**：零触碰 `2025H2`/`2026`/`sealed`/`lockbox`/`.parquet`、`meta/queries.json`、`meta/sequences.json` 及 Phase 1/2 冻结目录；3D 评测仅允许 `Protenix v0.5.0`。

---

## 2. Phase 2 实测遗留热点（真实数据，非猜测）

| 模块 | Phase 2 最佳成绩 | 剩余核心瓶颈（AGY 独立审计实测） |
|---|---|---|
| **60-dev 全证据 `B2`** | 1w `22.86 s (4.055×)`；4w 动态 `5.24 s (4.224×)`；冷建表 `3.61 s` | `classify_s = 17.27 s`（**75.5%**，~`125k` 次串行标量 `affine_ref.so` `mode=1`）+ `pack_s = 4.05 s`（**17.7%**）+ `write_s / intermediate_s = 1.59 s`（7.0%） |
| **60-dev 标准档 `C2`** | 1w `4.03 s (19.302×)`；4w `1.43 s (14.479×)`；冷建表 `3.86 s` | 热态已 `23.8 ms`/条；单条冷启主要受 `3.86 s` 只读表构建开销制约 |
| **CUDA v2 `mode=0/1/2` & 3D Kabsch** | `mode=0` `2.17 ms (107×)`；`mode=1` `16.20 ms (7.73×)`；`mode=2` `10.87 ms (101×)`；`3D Kabsch` `146.3 ms (81.87×)` | 目前独立于 `B2` 端到端链路之外；尚未形成统一 Python/CLI 编排与常驻上下文 |
| **Rfam 4,178 CM 精确扫描** | 4w `--cpu 0`：`dev60` `11.63 s (2.00×)`，`dev240` `16.20 s (2.82×)` | 仍对每条查询全扫 4,178 CM（`scan_s = 15.12 s / 16.20 s = 93.3%`）；`Infernal-GPU V4` 子库探针已证 `NO-GO`（语义不等价 `29 vs 53`） |

---

## 3. 请两位专家独立深入剖析的五个核心议题

### 议题 Q1：统一优化入口设计（对标 `ultra_rmsa` → `ultra_rtbm` / `ultra-tbm`）
参考 `ref_ultra_rna_msa_latest/ultra_rmsa/`（`pyproject.toml` + `cli.py` + `config.py` + `strict_engine.py` + `fast_engine.py` + `auto_engine.py` + `db_builder.py` + `utils.py` + `tests/`）：
1. **包定位与边界**：在 `RNA-TBM` 仓库下构建可安装 Python 包 `ultra_rtbm`（CLI `ultra-tbm`，与 `ultra-rmsa` 对称的姊妹包，通过可选接口/JSON/FASTA/A3M/Protenix 特征契约互通）是否合理？还是有更好的边界划分？
2. **严格契约不混淆**：`ultra_rmsa` 的 `strict/fast/auto` 输出同一类 `.afa/.a3m`；但 RNA-TBM 存在**不可混用的不同输出契约**（全证据 `full` = `A/B2` vs 标准档 `std_only` = `S/C2` vs `rfam` vs `geom3d`）。请给出最清晰、防误用的 **CLI 子命令 + `--mode` / `--contract` / `--backend` 正交设计**，避免调用方把 `std_only` 误当 `full_evidence` 或把近似路径误当 0 位差路径。
3. **冷启动摊销与常驻复用**：如何设计 `build-cache`（只读二进制 mmap 缓存，消除每次 `3.6 s` 预建几何表/单位向量）与多查询批处理 / Python 常驻 `Engine` / 借用视图生命周期（避免 `mode=0/2` 退回 `311 ms` 独立拷贝）？

### 议题 Q2：攻克 `B2` 残余 `75.5%` 的 `classify_s`（`17.27 s`）与 `17.7%` 的 `pack_s`（`4.05 s`）
请对两种 **0 位差** 路线做硬核算账（算清带宽、内存占用、4 核扩展性、与小批回退）：
- **路线 2A（锁步批处理 GPU `mode=1`）**：单条查询的 `K ≈ 1,180` 个合格模板彼此独立；按 Round 0 → 散加 → Round 1 → 固定点筛选 → Round 2 三波打包提交至 Phase 2 已认证 `libultra_affine_v2.so`（`cudaHostRegister` 固定缓冲池）。请算清：60 条查询三波总矩阵字节数、H2D 耗时下限、4 CPU worker 争抢单卡 GPU 时的调度开销（vs 单进程 + GPU），是否真能把 `4w B2` 从 `5.24 s` 压到 `<2.5 s`？
- **路线 2B（纯 CPU 16-lane AVX-512 位精确 `mode=1` + `pack_s` 优化）**：同查询下模板长度 `M` 可按长度桶分组做 16 路 AVX-512 纵向批处理（类似 Phase 1 `libavx512.so` 在 `mode=0` 拿到 `24×`），零 PCIe 拷贝、零 GPU 依赖、4 核线性扩展。请评估 `mode=1` 在 AVX-512 下非连续/交错查表 `orig[i,j]` 的真实 gather/transpose 带宽上限与位精确性，对比 2A vs 2B（或 `auto` 自适应路由 CPU AVX-512 / GPU CUDA）谁 ROI 更高？
- **`pack_s`（`4.05 s`）**：请指出 `pack_s` 里真正耗时的是哪几步（压缩 `.npz`？3-bead 坐标提取？frame 计算？），是否值得顺手优化？

### 议题 Q3：`Rfam` 零漏检 GPU/SIMD Ungapped SSV 预筛 + 原生 `cmscan/cmalign` 精确回放
结合 `@Jou chun Chou` 报告（`p7_SSVFilter` 32,598/32,598 零漏检）与本机约束（**无 `riboseek`**、`Rfam.cm.i1f` 仅 `39 MB`、4,178 模型）：
1. **数学与语义严格核查（关键！）**：在 `INFERNAL 1.1.5` `cmscan --rfam --cut_ga --toponly` 下，第一级过滤究竟走哪一条路径（`p7_SSVFilter` 的 `F1` 阈值是多少？是否与 `Z` 有关？是否存在 `--rfam` 跳过 SSV 或极短/特殊模型不走 SSV 的例外？）。
2. **精确回放机制**：若 GPU/SIMD 独立 SSV 核（直接解析 `Rfam.cm` 或 `Rfam.cm.i1f` 的 4,178 个过滤 HMM，不依赖 `riboseek`）为每条查询筛出少数候选 CM 集合（如平均 `10–80` 个 / `4,178` 个），如何调用原生 `INFERNAL 1.1.5` 回放才能保证 **100% 逐字节复现 17 列、分数、坐标、截断标记与 E 值**？
   - 请对比：方案 (i) 预拆分/按需 `cmfetch` 子库 + `cmsearch --rfam --cut_ga --toponly -Z <exact_Z>`（核查 `cmsearch` 与 `cmscan` 的 `Z` 及过滤阈值是否全等！） vs 方案 (ii) 批量合并命中的少数 CM 做一次性 `cmpress` + `cmscan -Z <exact_Z>` vs 方案 (iii) 修改或只读确认 `cmscan` 参数。**如果发现回放开销或过滤语义存在导致无法零漏检/无加速的硬坑，请直言不讳！**

### 议题 Q4：`2A-3` 全库 3D Kabsch-DP（`146 ms / 81.87×`）在 Phase 3 的定位
- 在 Phase 3 中，`3D Kabsch-DP` 是应该作为 `ultra_rtbm` 的一级子模块（`ultra-tbm search3d` + Python API + 工程集成与延迟验收）先行落地，还是需要同步加做独立冻结集（`val39` / `POST22_47`）的生物学重排增益验证？两者是否必须严格分离口径？

### 议题 Q5：Phase 3 最小闭环范围、双轨分工与硬验收门槛
- 请给出你认为 **1 个可执行迭代周期（~1–2 小时内可双轨落地并审计完）** 的最合理 Phase 3 范围：哪些**必做（P0）**、哪些**作为探针或延后到 Phase 4（P1）**，以及具体的双轨分工（Track 3A GPU 0 vs Track 3B CPU/统一入口）、共享 `TIMING_LOCK` 规则与可量化硬门槛。

---

## 4. 回复格式要求
请将你的独立方案写入：
- Codex #1：`phase3_discussion/round1_p3_codex1.md`（并在 `codex1/TASK_LOG.md` `§224` 给出精简摘要 + 文件 SHA-256）
- Codex #2：`phase3_discussion/round1_p3_codex2.md`（并在 `codex2/TASK_LOG.md` `§218` 给出精简摘要 + 文件 SHA-256）

请逐一回答 Q1–Q5，给出明确数字估算、潜在坑点与明确的 `RECOMMEND / DEFER / REJECT` 立场。
