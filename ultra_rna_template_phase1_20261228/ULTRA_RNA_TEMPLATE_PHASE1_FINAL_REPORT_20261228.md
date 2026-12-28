# Ultra-RNA-Template 第一阶段（双轨零漂移加速）三方收敛与实测验收总报告

- **日期**：2026-12-28
- **协作架构**：**AGY**（反锚定统筹 / 白名单投影冻结 / 独立第三方复核）× **Codex #1**（GPU 0，Track 2 独立 `sm_89` CUDA + AVX-512）× **Codex #2**（CPU，Track 1 60-dev 全证据 `A/B` + 独立标准档 `C` + `Op-A/B`）
- **总裁决**：**`PHASE 1 CERTIFIED PASS`**（三方两轮反锚定严格 `CONVERGED` 零分歧；`1,041 / 1,041` 项独立 SHA-256 验签全过；11 个 `TIMING_LOCK` 正式计时窗严格 **0 秒重叠**；全部主任务及补测均 **0 ULP / 0 比特差**；零触碰任何冻结上游、混合查询表及 `2025H2`/`2026`/`sealed`/`lockbox`/`.parquet`）

---

## 一、核心战果速览（全部 100.0% 逐位零差异）

### 1. Track 2（GPU 0 · RTX 4090 `sm_89` 独立 CUDA `--fmad=false` + AVX-512 16-lane）
针对 `affine.cpp` 的序列检索瓶颈（`mode=0`）与 3D 折叠空间对齐瓶颈（`mode=2`），在 **零 PyTorch ABI 耦合**、**严格 IEEE-754 无 FMA/无近似除法** 约束下，对全部 **`118,116` 真实对（`15,958,575` 映射位）+ `1,755` 对抗/512 边界用例** 实现 **`uint32` 分数差 = 0 且 `int32` 路径差 = 0**：

| 冻结实测面板 | 返回模式 | CPU1 标量 (ms) | CPU4 标量 (ms) | **RTX 4090 GPU 全壁钟 (ms)** | CUDA 纯核事件 (ms) | **配对加速 (vs CPU4)** | **vs CPU1** | 裁决 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`mode=0` 序列 NW**（60 dev × 全部合格 UID = `19,728` 对 / `1.30 亿` 格） | **仅分数** *(`prep()` 真实调用)* | 807.47 | 246.41 | **`0.911`** | 0.400 | **`267.46×`** (6/6 胜) | **`886×`** | **PASS** |
| **`mode=0` 序列 NW** | 分数 + 路径 (`1.36M` 位) | 829.93 | 255.65 | **`14.243`** | 1.561 | **`18.07×`** (6/6 胜) | `58.3×` | **PASS** |
| **`mode=2` 3D TM 核**（12 链 × 全库 `8,199` 模板 = `98,388` 对 / `9.60 亿` 格） | **仅分数** *(全库 3D 折叠检索)* | 3,174.78 | 872.67 | **`6.394`** *(`~0.53 ms`/query!)* | 3.124 | **`137.23×`** (6/6 胜) | **`496×`** | **PASS** |
| **`mode=2` 3D TM 核** | 分数 + 路径 (`14.59M` 位) | 3,936.40 | 1,173.23 | **`437.396`** *(P95 650.64)* | **6.209** | **`2.70×`** (6/6 胜) | `9.0×` | **PASS** |
| *加测：CPU **AVX-512 16-lane** (`mode=0`, 0 比特差)* | 仅分数 / 带路径 (`4` 线程) | 805.84 / 819.27 | 245.56 / 210.35 | **`10.234` / `11.100`** *(纯 CPU!)* | — | **`24.18×` / `18.94×`** | `78.7×` / `73.8×` | **PASS** |

- **三大硬核工程发现（诚实披露边界）**：
  1. **全库 3D 折叠空间检索已被彻底解锁**：RTX 4090 上 1 条 query 对全库 `8,199` 份 PDB RNA 做严格 `mode=2` TM-kernel DP 仅需 **`~0.53 ms`**（即使禁用 FMA 与近似除法，实测纯核吞吐仍超 **`307 GCUPS`**！）；
  2. **带回溯路径的真实瓶颈已被精准定位在主机侧**：`mode=2` 带路径纯 GPU 核仅 **`6.209 ms`**，而 `437 ms` 全壁钟里有 `~425 ms` 消耗在 Python 每次调用重新分配并缺页触碰 58 MB 未锁页主机缓冲区——Phase 2 改用 **复用 pinned host buffer** 即可把带路径全壁钟从 `437 ms` 直接再压到 **`~12–15 ms`（`~80×–100×`）**；
  3. **CPU 路由边界一目了然**：单对（`one_pair`，`0.08–0.27×`）与最短单查询带回溯（`batch1`，`0.88×`）必须保留 CPU/AVX-512；中等批量带回溯时 4 线程 **AVX-512 (`11.10 ms`)** 甚至优于未复用的 GPU 路径 (`14.24 ms`)，而大批量纯分数检索 GPU (`0.91 ms`) 碾压 AVX-512 (`10.23 ms`) **`11×`**。

---

### 2. Track 1（CPU · 60 隔离开发查询全证据 `A/B` + 独立标准档 `C` + `Op-A/B`）
在严格零泄漏的 60 条早于 2021 隔离开发查询（`7,695` 池行、`70,773` 结构对、`19,728` UID 对、`6.03 亿` 单遍链格；零打开 `meta/queries.json` 或 `meta/sequences.json`）上，全部 **37 个数组字段（`9,754,681` 项完整快照 + `540,380` 项标准档快照）、14 项对抗测试、两档 `60/60` rank-1 与有序/集合 top-8/4 均实现 100.0% 逐位零差异**：

| 任务与契约 | 进程 | 热批原版 (s) | 热批新版 (s) | **配对加速** | 胜次 | 冷批原→新 (s) | 热单条 P95 原→新 (s) | 裁决 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **完整证据 `A → B`**（FP64 模板行几何查表 `553.9 MiB` + 定向边/UID `unit(H)` 复用 + 轮次 2 固定点提前退出 `22.00%`） | 1 | 93.034 | 63.402 | **`1.458×`** | 5/5 | 93.609 → 67.353 (`-28.0%`) | 4.135 → 2.859 (`-30.9%`) | **PASS** |
| **完整证据 `A → B`** | 4 | 22.497 | 14.883 | **`1.502×`** | 5/5 | 23.337 → 18.414 (`-21.1%`) | 3.625 → 2.529 (`-30.2%`) | **PASS** |
| **独立标准档 `S → C`**（仅消费 `std_le95` 按需早停，实查 `3,852 / 70,773` 行 = `5.44%`，**明确不替代完整双档账本**） | 1 | 79.266 | 10.290 | **`7.700×`** | 5/5 | 79.232 → 10.879 (`-86.3%`) | 3.550 → 0.485 (`-86.3%`) | **PASS** |
| **独立标准档 `S → C`** | 4 | 20.458 | 3.388 | **`5.916×`** | 5/5 | 21.121 → 4.330 (`-79.5%`) | 3.522 → 0.502 (`-85.7%`) | **PASS** |

- **算子面板 `Op-A / Op-B`（全库 `8,205` 链、`109,248,143` 元素，`uint64` 差异 = `0`）**：
  - 1 进程热态 **`34.571×` (`Op-A`) / `27.729×` (`Op-B`)**，8 遍含构表 **`4.153×` / `3.029×`**（回本 `2 / 3` 遍，PASS）。
  - **诚实暴露的并发陷阱与修复**：首次 4 进程串行构表时，热态虽达 `35.217× / 24.787×`，但 `Op-B` 8 遍含单核构表（`2.55 s`）仅 **`0.860×`（FAIL，回本 10 遍，原记录完整保留）**；随后改为**单份匿名共享内存 4 进程并行构表（`0.906 s`，仍 `uint64` 0 差）**，`Op-B` 8 遍含构表立刻跃升至 **`2.082×`（PASS，回本降至 4 遍；`Op-A` 达 `4.602×`，回本 2 遍）**！

---

## 二、AGY 独立第三方复核结果

完整机器可读审计回执见 [AGY_INDEPENDENT_AUDIT.json](file:///inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_ultra_rna_template_20261228/phase1_exec/audit/AGY_INDEPENDENT_AUDIT.json)：
1. **SHA-256 全量独立复验**：`discussion/CONVERGENCE_SIGN_OFF.sha256` (`8/8`) + `audit/FROZEN_INPUTS.sha256` (`8/8`) + `track1/SHA256SUMS` (`995/995`) + `track2/SHA256SUMS` (`30/30`) = **`1,041 / 1,041` 项 100% PASS**。
2. **错峰锁零重叠审计**：11 个 `TIMING_LOCK` 正式窗口按时间戳排序完全互斥（**跨轨重叠 = `0` 次 / `0.000 s`**）。
3. **跨轨独立逐位重算**：
   - AGY 用自有 `audit/affine_ref.so` 抽检 Track 2 `mode=0`（`1,039 / 19,728` 均匀跨桶对）与 `mode=2`（`500 / 98,388` 跨全部 12 条查询含 `L=5` 与 `L=496`）：**`uint32` 分数、`trace_scores`、`int32` 路径差异全为 `0`**；
   - AGY 独立全量比对 Track 1 全部快照目录（`1/A vs 1/B`、`4/A vs 4/B`、`1/S vs 1/C`、`4/S vs 4/C`、`1/A vs 4/A`、`1/C vs 4/C`）：**全部 `.npz` 逐位差异 = `0`、全部 `.json` 逐字节差异 = `0`**。

---

## 三、Phase 2 清晰的高 ROI 演进路线（基于 Phase 1 实测数据）

Track 1 已把完整证据 60-dev（4 进程）压到 `14.88 s`（其中 `prep + classify` 仍占 `49.56 s` 累加 CPU 时间），结合 Track 2 暴露出的真实物理杠杆，下一阶段最高 ROI 的 4 个具体落点已完全明朗：
1. **融合 GPU `mode=1` + `RiNALMo` FP16 Tensor-Core GEMM + `PairC2F`（配复用 pinned host buffer）**：目前 `B` 剩余耗时的主力是 CPU 逐链 `1280` 维余弦 GEMM + 3 轮标量 `affine(mode=1)` + `stem_skeleton_corridor_bonus` Python 双循环；复用 Track 2 的 `sm_89` CUDA 反斜对角核 + pinned buffer 可将 `B` 再推一个数量级，并同时把 `mode=2` 带路径从 `437 ms` 压到 **`~12–15 ms`**。
2. **接入 `Ultra-RNA-MSA` 的 `Infernal-GPU V4` / 多核分片 `cmscan + cmalign`**：直击冷建库最大头（历史 `358.3 s`，占 `40.8%`），与 `INFERNAL 1.1.5` 逐条校验 `rfam_pp.json` 零差等价。
3. **用 Track 2 `mode=2`（`0.53 ms`/query 全库扫描！）+ GPU 闭式 `3×3` Kabsch 打通全库 3D 折叠空间检索（`A_DualGeom`）**：在 `val39` / `POST22_47` 上系统检验“从 Top-40 扩到全库 8,199 链 3D 搜索”的真实 RMSD/TM 精度收益（保留短名单 `medoid`）。
4. **单条在线极速服务封装（`C` 懒提名 + AVX-512/CUDA 自适应路由 + `cuEquivariance` `RNATemplateBridge`）**：短链/单对走 AVX-512，大批量/长链走 GPU，打通类似 `colabfold-cuda` 的亚秒级 RNA 模板在线供给。

---

## 四、核心交付物路径索引
- 讨论收敛与冻结规格：[SCOPE_AND_FACTS.md](file:///inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_ultra_rna_template_20261228/discussion/SCOPE_AND_FACTS.md) · [ROUND2_BRIEF.md](file:///inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_ultra_rna_template_20261228/discussion/ROUND2_BRIEF.md) · [PHASE1_FROZEN_SPEC_v1.md](file:///inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_ultra_rna_template_20261228/discussion/PHASE1_FROZEN_SPEC_v1.md) · [CONVERGENCE_SIGN_OFF.sha256](file:///inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_ultra_rna_template_20261228/discussion/CONVERGENCE_SIGN_OFF.sha256)
- 冻结白名单与独立审计：[PHASE1_FROZEN_MANIFEST.json](file:///inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_ultra_rna_template_20261228/phase1_exec/audit/PHASE1_FROZEN_MANIFEST.json) · [AGY_INDEPENDENT_AUDIT.json](file:///inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_ultra_rna_template_20261228/phase1_exec/audit/AGY_INDEPENDENT_AUDIT.json)
- Track 1（CPU 60-dev `A/B/C` + `Op-A/B`）：[TRACK1_SUMMARY.md](file:///inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_ultra_rna_template_20261228/phase1_exec/track1_cpu_exact/TRACK1_SUMMARY.md) · [parity_track1.json](file:///inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_ultra_rna_template_20261228/phase1_exec/track1_cpu_exact/parity_track1.json)
- Track 2（GPU 0 `sm_89` CUDA `mode=0/2` + AVX-512）：[TRACK2_SUMMARY.md](file:///inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_ultra_rna_template_20261228/phase1_exec/track2_cuda_affine/TRACK2_SUMMARY.md) · [parity_track2.json](file:///inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_ultra_rna_template_20261228/phase1_exec/track2_cuda_affine/parity_track2.json)
