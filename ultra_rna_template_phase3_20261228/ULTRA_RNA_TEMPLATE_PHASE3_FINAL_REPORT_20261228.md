# Ultra-RNA-Template Phase 3 总报告：统一优化入口 `ultra_rtbm`（`ultra-tbm`）、只读 `mmap` 缓存、独立 3D 检索与全链路归因（2026-12-28）

> **总体审计裁决（AGY Independent Audit `overall_pass: true`）**：
> - **统一优化入口 `ultra_rtbm`（CLI `ultra-tbm`，对标姊妹包 `Ultra-RNA-MSA/ultra_rmsa`）**：**CERTIFIED PASS** —— 可离线安装至仓库外干净目录（`pyproject.toml` + `ultra_rtbm/` 16 模块 + `tests/test_contracts.py` **20/20 全过、0 跳过**），CPU-only 环境零 CUDA/Torch 导入，强制正交契约（`full_evidence` / `std_only` / `rfam` / `search3d` / `build-cache` / `inspect`），每次运行唯一 `run_id` + 原子 `run_manifest.json`，零静默降级。
> - **只读不可变 `mmap` 缓存（`1.315 GB` 核心三表，7,695 允许池行）**：**双契约均过默认启用双硬门（PASS）** —— 4 核冷全批配对提速 **`1.253×` (`full_evidence`: `10.69 s → 8.53 s`) / `1.524×` (`std_only`: `7.03 s → 4.36 s`)**（均过 `≥1.20×`），预固定 6 条单键全新进程冷启逐键中位 **`57.1%–73.8%` / `56.3%–61.6%`**（均过 `≤75%`），热态增幅 `≤1.47%`（远优于 `≤10%`），约 7 次冷批即回本，4w 进程 PSS 下降 `16.4%`。
> - **包装零退化 & 全量零位差（Track 3B，Codex #2 `§223`）**：180 批检索 **13,104 个正式快照文件 0 差**；4 组端到端包装热批增幅仅 **`-0.96%` 至 `+2.85%`**（全过 `≤10%`）；`Rfam` 4 核 `dev240` 三组配对中位增幅 **`+6.90%`**（过 `≤10%`，投影与空键全等）。
> - **独立 `search3d`（Track 3A，Codex #1 `§229`，GPU 0 + 内嵌适配器）**：**13/13 门槛全过（PASS）** —— `12×8,199` `P=4×I=3` 6 组 AB/BA 正式配对常驻借用热批中位 **`147.866 ms`**（`≤165 ms`）、P95 **`152.689 ms`**（`≤185 ms`）、配对加速 **`78.789×`**（`≥20×`）；5 个数组 + `175,130,640` 中间路径点 0 差，171 退化探针 & 1,024 独立 NumPy 裁判（`max |ΔTM| = 2.92×10⁻¹⁴`）& 78 项负测 & 84 组单键复核全过。集成包零环境变量下 `ultra-tbm search3d --backend auto` 在 GPU 0 自动解析 `cuda` 且 5 数组逐字节一致。
> - **两大高价值实证归因（直接指导 Phase 4 避免走弯路）**：
>   1. **`B2` 互斥剖分（覆盖 `96.6% / 98.4%`）**：`classify`（`16.81 s`）中 `affine_R0/R1/R2`（`193,942` 张矩阵 / `1.690G` 格 = `6.759 GB` FP32）占 `10.76 s`（`64.0%`），而 **`pre_u` 余弦矩阵乘竟占 `4.48 s`（`26.6%`）**；`pack`（`4.02 s`）中 **`medoid` FP64 SVD 占 `1.67 s`（`41.7%`）**；可逆 `q` 复用成功消除 60 次重复 `prep`（`0.34 s`，180 文件 0 差）。
>   2. **`Rfam` `cmscan --timeF1` 诊断**：`dev240` 全程 4w 墙钟 `14.778 s` 中 `--timeF1` 仅 **`0.588 s`（`4.0%`）**，单条 `s2800`（125 nt）常规耗时 `8.98–9.26 s` 而 `--timeF1` 仅 `0.01 s`（已通过 SSV 产出 187 普通 + 8 HMM-only 窗口及 8 个 CYK 包络后 0 命中）—— **实证否决了在 `cmscan` 上手写 GPU SSV 核的收益假设（Amdahl 上限仅 `1.04×`）**，明确指出 Phase 4 真正抓手是 **动态查询窃取调度（消除 `s2800` 阻塞）+ 后级 F2–F6 / CYK 加速**。
> - **独立审计总计**：**`15,735 / 15,735`** 项 SHA-256 校验通过；**`45 / 45`** 个 `TIMING_LOCK` 窗口 **0 ms 重叠**；可选 P1 单所有者 `mode=1` GPU 探针按冻结先后顺序标注 `EXPERIMENTAL_ONLY / NOT_RUN`（留待 Phase 4 与 `pre_u` / `medoid` 联合立项）。

---

## 1. 统一包架构：`ultra_rtbm`（`ultra-tbm`）vs 姊妹包 `ultra_rmsa`

在 `RNA-TBM` 仓库根目录直接提供与 [`Ultra-RNA-MSA/ultra_rmsa`](https://github.com/AshHuHK/Ultra-RNA-MSA/tree/main/ultra_rmsa) 对称的可安装 Python 包（`pyproject.toml` + `ultra_rtbm/` + `tests/`），同时严格执行 RNA-TBM 专属的零漂移与契约隔离纪律：

| 命令行入口 | 输出契约 | 模式 | 后端解析（`auto` 仅限同契约同精度） | 等价性与安全约束 |
|---|---|---|---|---|
| `ultra-tbm search --contract full_evidence` | `FullEvidenceV1`（必填，拒简写） | `exact` | `auto` → `cpu-exact`；可选 `cpu-ref` | 37 字段 `9,754,681` 元素 + 60 JSON + 180 文件对 Phase 1 `A` **0 位差**；4w 动态派发；默认验签启用 `mmap_dev`（`--no-cache` / `--no-reuse-q` 可关） |
| `ultra-tbm search --contract std_only` | `StandardV1`（必填） | `exact` | `auto` → `cpu-exact`；可选 `cpu-ref` | 9 字段 `540,380` 元素对 Phase 1 `S` **0 位差**；类型层禁止传给 `full_evidence` 消费端 |
| `ultra-tbm rfam --panel dev60\|dev240` | `RfamEvidenceV1` | `exact` | `auto` → `infernal-cpu` | 原生 1w / 4w `--cpu 0` 精确分片；17 列、顺序、RF/PP、`sto_id` 投影与空命中逐字节一致 |
| `ultra-tbm search3d --panel <npz>` | `GeometryV1` | `deterministic` | `auto`（有 `sm_89` GPU 选 `cuda`，否则 `cpu4`）；显式 `cuda` 无卡必报错 | `P=4×I=3` 确定性单侧 Jacobi SVD；内嵌 3A 适配器，CPU-only 零 CUDA/Torch 导入；只读借用视图带租约与代际保护 |
| `ultra-tbm build-cache --cache-dir <dir>` | `CacheManifestV1` | — | `cpu` | 单写者锁构建不可变只读 mmap 缓存，全量校验后原子发布；并发竞争实测拒绝第二写者 |
| `ultra-tbm inspect [--verify-cache]` | `InspectReportV1` | — | `cpu` | 资产/工具/ABI/SHA-256 诊断与缓存完整性验签，不做检索 |

---

## 2. Track 3B 实测：统一包装开销、只读 `mmap` 缓存与原生 `Rfam`

产物目录：`phase3_exec/track3b_pkg_and_cpu/`（`SHA256SUMS` `15,610 / 15,610` PASS；`TRACK3B_SUMMARY.md`、`parity_track3b.json`）。

### 2.1 统一入口 `ultra_rtbm` vs Phase 2 原生直调（同调度 3 冷 + 1 预热 + 5 热交替配对）

| 契约与进程 | 调度策略 | 冷批 直调 / 包装 (s) | 热批 直调 / 包装 (s) | 热批增幅 | 配对增幅 | 热键 P95 直调 / 包装 (ms) | P95 增幅 | 门槛（≤10%） |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `full_evidence` 1w | 静态 | `27.251 / 27.431` | `22.344 / 22.356` | **`+0.06%`** | `+1.04%` | `1200.17 / 1159.92` | **`-3.35%`** | **PASS** |
| `full_evidence` 4w | 动态派发 | `10.301 / 11.038` | `5.024 / 4.976` | **`-0.96%`** | `-0.64%` | `978.88 / 980.20` | **`+0.13%`** | **PASS** |
| `std_only` 1w | 静态 | `9.058 / 9.341` | `3.930 / 3.939` | **`+0.22%`** | `+0.33%` | `208.23 / 208.30` | **`+0.03%`** | **PASS** |
| `std_only` 4w | 静态 | `6.700 / 6.869` | `1.409 / 1.449` | **`+2.85%`** | `+2.84%` | `212.22 / 213.22` | **`+0.47%`** | **PASS** |

> 180 批正式检索共核对 **13,104 个快照文件，差异数 0**；39 项原对抗检查 + 20 项新契约/负测全过。

### 2.2 只读不可变 `mmap` 缓存（`1,319,482,826 B` 总载荷；构库 `12.250 s`，含复核发布 `13.855 s`）

| 契约 | 校验 / 映射 / 首次触页 (s) | 验证有效吞吐 | 4w 冷全批 无缓存 / 缓存 (s) | **冷全批配对倍数**（门 `≥1.20×`） | 4w 热批增幅 / P95 增幅 | 4w 冷批 PSS 无 / 有 (MiB) | 6 键单键冷启比中位（门每键 `≤75%`） | 回本冷批 | 默认启用判定 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`full_evidence`** | `1.153 / 0.0025 / 0.326` | `1,144.5 MB/s` | `10.685 / 8.529` | **`1.253×`** | `+0.60% / +1.47%` | `1,997 / 1,670` | **`62.73%`**（每键 `57.1%–73.8%`） | `7` | **PASS（默认启用）** |
| **`std_only`** | `0.922 / 0.0022 / 0.287` | `1,431.8 MB/s` | `7.028 / 4.357` | **`1.524×`** | `+0.66% / +0.97%` | `2,015 / 1,692` | **`57.08%`**（每键 `56.3%–61.6%`） | `7` | **PASS（默认启用）** |

> **诚实边界披露**：在预固定 6 条单键（`2LJJ_A`, `4JRC_B`, `5FW3_A`, `5XY3_4`, `6ND4_2`, `6Z1P_Aa`）各 3 次配对中，`full_evidence` 下 `5XY3_4` 的三次配对比中位数为 `73.83%`（过 `≤75%` 门），但其中单次最高测量值与两臂中位相除均为 `77.94%`，全部原始明细保存在 `cache_singles.tsv`。

### 2.3 原生 `Rfam` 4 核回归与 `cmscan --timeF1` 诊断

| 面板 | 原生 4w (s) | `ultra-tbm rfam` 4w (s) | 各对增幅 | 中位增幅（门 `≤10%`） | 17 列 / canonical / `dev2171` 投影 | `--timeF1` 4w 墙钟 vs 常规 |
|---|---:|---:|---|---:|---|---|
| `dev60` | `11.949` | `12.511` | `+4.70%` | `+4.70%` | 100% 逐字节一致（含 35 空命中） | **`0.264 s` vs `11.289 s`（`2.3%`）** |
| `dev240` | `16.147 / 16.102 / 16.307` | `17.874 / 17.212 / 17.116` | `+10.70%, +6.90%, +4.96%` | **`+6.90%` PASS** | 100% 逐字节一致（含 172 空命中） | **`0.588 s` vs `14.778 s`（`4.0%`）** |

> **关键发现**：`dev240` 首对 `+10.70%` 略超 10%，三组中位 `+6.90%` 过门；`s2800`（125 nt）常规 `8.98 s` vs `--timeF1` `0.01 s`（普通 SSV 窗口 187 / 172，CYK 后包络 8，最终 0 命中），直接证实 F1 仅占 `dev240` 扫描时间的 ~4%，绝大部分时间花在 SSV 通过后的后级阶段与单条长尾阻塞上。

---

## 3. Track 3A 实测：独立 `search3d` 适配器（GPU 0）与借用租约

产物目录：`phase3_exec/track3a_geom_and_gpu/`（`SHA256SUMS` `63 / 63` PASS；`TRACK3A_SUMMARY.md`、`parity_track3a.json`、`REPRODUCE.md`）。

| 指标（`12×8,199` `P=4×I=3`，`1,180,656` DP / `11.52B` 格） | 样本数 | 中位数 | P95 | 验收门槛 / 备注 |
|---|---:|---:|---:|---|
| CPU4 常驻借用全批（同场基线） | 6 | `11,701.488 ms` | `11,975.008 ms` | AB/BA ×3 交替 |
| **CUDA 常驻借用全批** | 6 | **`147.866 ms`** | **`152.689 ms`** | **PASS**（`≤165 ms` / `≤185 ms`） |
| **同场配对加速比** | 6 | **`78.789×`** | `81.285×` | **PASS**（`≥20×`，最慢 `75.25×`） |
| CUDA 全批独立副本（含主机复制 `411.7 ms`） | 6 | `562.462 ms` | `892.777 ms` | 单独报告所有权成本 |
| CUDA 热单键（12 键逐一提交） | 72 | `12.353 ms` | `61.131 ms` | 12 键累加中位 `265.83 ms` |
| 新进程冷 CLI 含 `88.3 MB` NPZ 落盘 + fsync | 3 | `1,002.478 ms` | `1,583.228 ms` | 对照 CPU4 单次 `13,439.75 ms` |

- **零漂移与安全边界**：5 个结果数组与 Phase 2 逐字节一致、`175,130,640` 中间路径点 0 差、171 退化探针全过、预固定 `np.linspace(0, 98387, 1024, dtype=int)` NumPy 裁判 **`max |ΔTM| = 2.924×10⁻¹⁴`**（`≤1e-5`）、84 组单键结果逐项对回全批无差、CPU4 40 项 + CUDA 38 项负测及 10 项嵌套内存检查全过（首轮发现并修复了 NumPy 1.26.4 结构化数组 `tolist()` 共享内存逃逸，旧版归档于 `initial/` 留证）。
- **可选 P1 状态**：`EXPERIMENTAL_ONLY / NOT_RUN`（遵循“双轨 P0 先总验收、不抢跑”的冻结纪律，未启动单所有者 GPU `mode=1` 探针，保持 CPU 默认路径）。

---

## 4. `B2` 互斥归因全景（`profile_classify_pack.json`）

独立单核 `dev60` 互斥剖析（180 文件与 Phase 1 `A` 0 差，与正式计时隔离）：

| 阶段 | 互斥覆盖率 | 净耗时前几项（1w `reuse_q=False` / `True`） | 核心工程启示 |
|---|---:|---|---|
| **`classify`**（`16.81 s`） | **`96.63%`** | `affine_R0` **`3.845 s`** + `affine_R1` **`3.713 s`** + `affine_R2` **`3.207 s`**（合计 **`10.765 s`，`64.0%`**）；**`pre_u` `4.479 s`（`26.6%`）**；`scatter` `0.472 s`；`prep` `0.282 s`；`corridor` `0.121 s` | 三波实测 `193,942` 矩阵 / `1.690G` 格 = `6.759 GB` FP32；单靠加速 DP 不可能突破 `pre_u` + `pack` 下限，Phase 4 需 **DP + `pre_u` GEMM 联合加速** |
| **`pack`**（`4.02 s`） | **`98.36%`** | **`medoid` `1.673 s`（`41.7%`）**；`pre_u` `0.447 s`；`nominate` `0.364 s`；`prep` `0.340 s`（`reuse_q=True` 降至 **0 次**）；`align` `0.294 s`；`features` `0.253 s`；`fill` `0.235 s`；`affine` `0.240 s` | `pack` 最大单热点是 `medoid` 3×3 FP64 SVD，其次为候选重放与特征提取 |

---

## 5. AGY 独立复核审计与集成包离线实测（`AGY_INDEPENDENT_AUDIT_P3.json`）

1. **全链路 SHA-256 校验**：Phase 1 冻结(8) + Phase 2 冻结(4) + Phase 2 Master(21) + Phase 3 收敛(5) + Phase 3 冻结(24) + Track 3A(63) + Track 3B(15,610) = **`15,735 / 15,735` PASS**。
2. **全量 `TIMING_LOCK` 窗口校验**：Track 3A 15 窗 + Track 3B 30 窗 = **`45 / 45` 窗口，0 ms 重叠**。
3. **集成包仓库外离线安装实测**（合并 `pkg/` + `geom3d_adapter.py` 至 `integrated_ultra_rtbm/`，安装到全新临时目录，**不设 `ULTRA_RTBM_GEOM3D_ADAPTER` 与 `ULTRA_RTBM_LIB_DIR`**）：
   - CPU-only 导入检查：`ZERO_CUDA_IMPORT_OK`（`sys.modules` 与 `/proc/self/maps` 零 `torch`/`libcuda`/`libcudart`/`librigid_gpu`）；
   - 完整单测：`test_contracts.py` **20/20 PASS（0 跳过）**（含真实 `mmap_dev` 损坏拦截 + 并发构建拒绝 + 租约与代际保护）；
   - 端到端 CLI：`ultra-tbm inspect` PASS；`search --contract full_evidence`（自动命中 `accepted_default` 缓存）6/6 文件对 Phase 1 `A` **0 差**；`search --contract std_only` 2/2 文件对 Phase 1 `S` **0 差**；
   - GPU 0 端到端 CLI：`ultra-tbm search3d --mode deterministic --backend auto` 自动解析 `cuda` 且 5 个数组对 Phase 2 `geom_gpu.npz` **100% 逐字节一致**；无卡时显式 `--backend cuda` 非零报错（绝不静默降级）。

---

## 6. Phase 4 演进建议（由本轮实证归因直接导出）

1. **`B2` 端到端深度加速（攻克实测 `90.6%` 分类 + `41.7%` 打包热点）**：联合加速 `classify` 中的 **`affine`（`10.76 s`）+ `pre_u` GEMM（`4.48 s`）**（GPU 融合或单所有者分波 + AVX-512 备选），并评估 `pack` 中 `medoid`（`1.67 s`）的无漂移 C++/批处理替代。
2. **`Rfam` 真实瓶颈优化（基于 `--timeF1` 仅占 `4%` 的实证）**：放弃低收益的独立 GPU SSV 核；优先实施 **`cmscan` 逐查询动态工作窃取**（消除 `s2800` 单条 `9 s` 长尾阻塞分片，预计即可把 `dev240` 4w 进一步拉低）+ 研究后级 F2–F6 / CYK 加速。
3. **独立审批的 3D 模板生物学评测（严格与工程基准分离）**：在冻结 `val39` / `POST22_47` 上，以零泄漏可部署预测坐标为查询、限定 `Protenix v0.5.0`，评估 `ultra-tbm search3d`（`12 ms/查询` 全库搜索）的真实 3D 重排收益。
