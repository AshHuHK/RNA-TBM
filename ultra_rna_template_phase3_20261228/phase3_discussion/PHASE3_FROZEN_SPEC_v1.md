# Ultra-RNA-Template Phase 3 冻结规格书（`PHASE3_FROZEN_SPEC_v1.md`）

> **三方签字状态**：**STRICT `CONVERGED`**（AGY × Codex #1 `§227` × Codex #2 `§221`，零阻塞分歧；依据 `PHASE3_CONVERGENCE_CANDIDATE_v1.md` SHA-256 `2eb4bc78653143961673461ac14fdf5ee6e21ba22138f086ac3fed70264b6320` 固化全部微调细节）。
> **执行前提**：本规格书仅供用户审阅拍板；**仅在用户明确批准后方可创建 `phase3_exec/` 并启动 Track 3A / Track 3B 实施**。

---

## 1. 三方反锚定独立核算锁定的核心事实（修正早期假设）

1. **`B2` 分类三波真实流量与 Amdahl 情景分析**：
   - `path0` 入口共调用 `71,991`（R0）+ `70,341`（R1）+ `54,858`（R2）= `197,190` 次；另 `pack` 阶段 `views` 直接比对 `1,218 × 3 = 3,654` 次，合计 **`200,844` 次 `mode=1`**。
   - 仅计 `classify` 三波（`193,586–194,933` 张矩阵，`1.606–1.733G` 格），有效 FP32 矩阵载荷为 **`6.422–6.932 GB`**（乐观 H2D `259–280 ms`），回传路径 `65.7–66.2 MB`。
   - 按 4w 动态 `5.241 s`（分类均摊 `3.867 s`、非分类 `1.374 s`），仅替换 DP 的乐观线性换算情景为 `2.67–2.86 s`（不作为实际下限）；**正式否决**将 `4w <2.5 s` 或 `1w <7 s` 作为本轮硬承诺。
   - `pack_s`（1w `4.045 s` / 4w 累计 `3.804 s`）**不含** `.npz` 压缩写回与重读（那两部分已在 `intermediate_s = 0.725 s` 与 `write_s = 0.867 s` 中），而是包含重复 `prep/retrieve`、1,218 候选 `views`、`features`、`medoid` FP64 SVD 与 `compact.fill`。
2. **`INFERNAL 1.1.5` `cmscan --rfam --cut_ga --toponly` 过滤与长尾实证**：
   - `Rfam.cm`（4,178 模型）由 **3,831 个普通 CM（`F1 = 0.06`）+ 347 个零碱基对 HMM-only（`hmmF1 = 0.02`）** 组成，均走 `p7_SSVFilter_longtarget`（带字节量化饱和与偏移）；`--rfam` 下 F1 不依赖 Z，正链每条有效搜索空间为整数 `Zq = 4,178 × Lq`。
   - 本机 `dev240` 三次 `scan1.log`（由 Codex #2 率先定位、Codex #1 核验）实测 125 nt 的 `s2800` 单条即耗 **`9.26–9.56 s`**（已通过 SSV 产生 187 个普通 + 8 个 HMM-only 窗口及 8 个 CYK 后包络，最终 0 命中）。因此 P0 保留原生 4w `--cpu 0` 精确分片，先补 `--timeF1` 诊断归因，**正式暂缓**独立 GPU SSV 核与改版 `cmscan`。
3. **对标 `ultra_rmsa`（commit `336e8f4`）的借鉴与禁区**：
   - **借鉴**：`pyproject.toml` 可安装 Python 包 + console script、类型化配置 dataclass、子命令解耦、独立建缓存命令、`StageTracer` 单调计时、离线安装与单元测试。
   - **明令禁止照搬**：禁止像 `ultra_rmsa/auto_engine.py` 按质量指标（`fastNf`）静默跨契约回退；禁止共用输出前缀造成前次产物残留；禁止硬编码个人/其他集群路径（如 `riboseek`）；禁止 CPU-only 路径导入 CUDA / Torch；禁止静默丢弃 A3M 插入或混用 `std_only` 与 `full_evidence` 类型。

---

## 2. 统一优化入口架构：`ultra_rtbm`（CLI `ultra-tbm`）

在 `RNA-TBM` 仓库下构建可安装姊妹包 `ultra_rtbm/` + `pyproject.toml`（CLI：`ultra-tbm`）：
- **零重依赖**：CPU 安装不导入 CUDA / Torch / `riboseek`；原生动态库经能力探针延迟加载，路径走显式资产清单 + 环境变量/相对解析；
- **运行隔离与可审计**：每次调用生成唯一 `run_id`，先校验再原子发布 `run_manifest.json`（含请求/实际后端、回退原因、工具与库 ABI/SHA-256、输入/输出摘要与 `StageTracer` 分段耗时）。

### 2.1 CLI 子命令与强正交契约

| CLI 命令 | 输出契约（固定/必填） | 允许的 `--mode` | 允许的 `--backend` | 等价性与硬约束 |
|---|---|---|---|---|
| `ultra-tbm search --contract full_evidence` | `FullEvidenceV1`（**必填**，拒绝简写） | `exact`（唯一允许） | `auto`, `cpu-exact`, `cpu-ref` | 37 数组（`9,754,681` 元素）+ 60 JSON + 180 文件对 Phase 1 `A` **0 位差**；4w 默认动态派发 |
| `ultra-tbm search --contract std_only` | `StandardV1`（**必填**） | `exact`（唯一允许） | `auto`, `cpu-exact`, `cpu-ref` | 9 数组（`540,380` 元素）top-8 对 Phase 1 `S` **0 位差**；类型层禁止传给 full 消费端 |
| `ultra-tbm rfam` | `RfamEvidenceV1` | `exact`（唯一允许） | `auto`, `infernal-cpu` | 原生 1w / 4w `--cpu 0` 精确分片；17 列、顺序、RF/PP、`sto_id` 投影与空命中全一致 |
| `ultra-tbm search3d` | `GeometryV1` | `deterministic`（唯一允许） | `auto`, `cuda`, `cpu4` | `P=4×I=3` 确定性单侧 Jacobi SVD；GPU vs CPU4 175.1M 路径点 0 差，`max \|ΔTM\| ≤ 1e-5` vs NumPy |
| `ultra-tbm build-cache` | `CacheManifestV1` | — | `cpu` | 独占同键锁构建不可变只读 mmap 缓存，全校验后原子发布；严禁含查询答案 |
| `ultra-tbm inspect` | `InspectReportV1` | — | `cpu` | 工具/库/ABI/SHA-256 诊断 + `--verify-cache` 缓存验签，不做检索 |

- **`--backend auto` 硬规则**：仅在同一契约、同一精度模式、已认证后端间切换；显式指定不可用后端、缺必需字段（如仅传 FASTA 却缺日期/资格/Ri/PP/先验）、契约冲突或请求未开放近似模式一律非零退出报错。
- **Python API**：提供 `RTBMEngine`（上下文管理器持有只读 mmap 与可控工作池，支持多查询批处理）与强类型分离方法 `search_full()`、`search_std()`、`rfam()`、`search3d()`；与 `ultra_rmsa` / `Protenix v0.5.0` 仅通过带版本、查询哈希与列映射的显式适配器互通，不暗中触发 MSA。
- **借用视图 vs 独立副本**：公共高层默认返回安全副本或落盘句柄；高吞吐接口通过上下文管理器返回只读借用视图并绑定租约与代际号，租约活跃期间拒绝覆盖、扩容或销毁；两者计时分列验收。

### 2.2 只读不可变 mmap 缓存（`build-cache`）

- 仅缓存当前授权开发折 `7,695` 允许池行的三大只读表（FP64 几何 `580,821,616 B` + 邻接 `72,602,702 B` + UID 单位向量 `661,601,280 B` = **`1,315,025,598 B`**）+ 茎块、掩码、池行号与 `int64` 相对偏移；禁存进程指针、查询答案或混放 `8,199` 几何库。
- 缓存键覆盖冻结清单 SHA-256、源数据哈希、折/排除策略、构表与归一化源码哈希、布局版本、字节序/dtype 与浮点编译选项；损坏/截断/越界/陈旧直接拒绝。
- 正式计时按预先固定的单键清单（1 条代表性小/中/长键组合或固定 6 键）与全量 60 键分列报告 `build_s`、`verify_s`、`mmap_s`、`first_touch_s`、`cold_single_query_s`、`cold_4w_batch_s`、`warm_batch_s`、RSS/PSS 与回本批数（不清系统页缓存并明确记录）。

---

## 3. 范围分级：P0 必做（~100–120 分钟） vs P1 可否决探针 vs Phase 4 延期

### P0（必做，双轨可审计闭环）
1. **统一可安装包 `ultra_rtbm`（`ultra-tbm`）+ 离线安装与负测 suite**（仓库外干净目录可安装，CPU-only 零 CUDA/Torch 导入）。
2. **只读 mmap 缓存 + `B2` 动态 4w / `C2` 接入 + `classify/pack` 归因与可逆 `q` 复用**：
   - 剖析与正式计时分离；`classify` 与 `pack` 各自互斥净耗时覆盖率须 **`≥ 90%`**；
   - `q` 复用限定单键生命周期、可开关关闭、保留全部断言与中间压缩落盘重读。
3. **独立 `search3d`（GPU 0 + CPU4 参考）接入**：复用已认证 `librigid_gpu.so` / `librigid_cpu.so`，补齐输入边界、坐标索引映射与借用租约负测。
4. **原生精确 `rfam` 接入 + `--timeF1` 诊断**：P0 严格沿用原生 4w `--cpu 0` 精确分片；另在 `dev60` / `dev240` 上运行轻量只读 `cmscan --timeF1`（含 `s2800` 同键常规对照）以定量评估 Phase 4 SSV 价值。

### P1（仅在 P0 全过且时间/归因支持时启动，绝不阻塞 P0）
- **Track 3A 单 GPU 所有者 `mode=1` 分波受控探针**：复用已认证 `libultra_affine_v2.so` + 双 224 MiB 连续注册锁页槽，先测 1w，视收益再测 3 生产者 + 1 GPU 提交者；记录每波真实矩阵数、格数、H2D/纯核/等待与全量零位差。
- **晋级默认条件（缺一不可）**：全证据 37 字段 + 60 JSON 0 位差 + 相对 P0 动态 4w CPU `B2` 配对中位 **`≥ 1.25×`**、`≥ 4/5` 胜、冷批与热键 P95 均不回退；仅有 1w 或未过线则保留实验标记，不切默认后端。

### DEFER 至 Phase 4
- 16-lane AVX-512 `mode=1` 第二套 CPU 实现；跨进程持久化 GPU daemon；独立 GPU SSV 预筛核与隔离版 `cmscan` 位图跳过补丁；近似检索模式；冻结 `val39` / `POST22_47` 上基于 `Protenix v0.5.0` 的 3D 模板重排生物学精度评测（须单独审批与冻结）。

---

## 4. 双轨唯一写入者、锁纪律与硬验收门槛

- **隔离执行树**：`phase3_exec/`（严禁修改 Phase 1/2 冻结目录）：
  - **Track 3A（Codex #1，GPU 0 ≤16 GiB，CPU `32–47,96–111`）**：独占 `phase3_exec/track3a_geom_and_gpu/`（`search3d` 适配层、CUDA 租约验证、可选 P1 单所有者 `mode=1` 探针）。
  - **Track 3B（Codex #2，CPU `48–63,112–127`，`CUDA_VISIBLE_DEVICES=""`）**：独占 `phase3_exec/track3b_pkg_and_cpu/`（`ultra_rtbm` 包骨架/CLI/配置/测试、`build-cache` mmap 缓存、`B2/C2` 接入与归因 + `q` 复用、原生 `rfam` 接入与 `--timeF1` 诊断）。
  - **AGY**：维护 `phase3_exec/audit/`（冻结接口清单、`TIMING_LOCK`、单键与 6 组 AB/BA 固定清单），合入 3A 适配器至最终集成包并独立审计、离线安装复测、封存 `MASTER_PHASE3.sha256`。
- **共享独占锁**：唯一 `phase3_exec/audit/TIMING_LOCK`（父进程持 `flock` 至全部子进程退出；另一轨在锁窗内严禁编译/自测/压缩/大文件 I/O）；每轨 `≤4` 计算 worker、`≤6` 总线程、`≤64 GiB` RSS、BLAS 单线程。

| 验收项 | 量化硬门槛（P0） |
|---|---|
| **安装与负测** | 仓库外离线安装后 CLI/API 同路由，CPU-only 零 CUDA/Torch 导入；错误契约、缺字段、显式不可用后端、坏/旧缓存、过期租约、并发构缓存全部拦截 |
| **端到端零位差** | `full_evidence`（1w/4w）：37 字段 `9,754,681` 元素 + 60 JSON + 180 文件对 Phase 1 `A` **0 位差**；`std_only`（1w/4w）：9 字段 `540,380` 元素对 `S` **0 位差**；39 项对抗测试全过 |
| **包装零退化** | 3 冷 + 1 预热 + 5 热同调度交替配对（对比 Phase 2 直调 `B2/C2`）：热批中位与热键 P95 增幅均 **`≤ 10%`** |
| **mmap 缓存默认门** | 默认启用须同时满足：**4w 冷全批配对中位 `≥ 1.20×`**、**全新进程固定单键冷启 `≤ 无缓存 75%`** 且热态增幅 **`≤ 10%`**；未达标则仅作显式 `--cache-dir` 选项 |
| **独立 `search3d`** | `12×8,199` 5 数组逐字节一致、`175,130,640` 中间路径点 0 差、171 探针全过、`max \|ΔTM\| ≤ 1e-5`（预固定 NumPy 样本索引）；6 组 AB/BA 常驻借用热批中位 **`≤ 165 ms`**、P95 **`≤ 185 ms`**、相对同场 CPU4 **`≥ 20×`**；独立副本/单条/冷 CLI 分列 |
| **原生 `rfam` 回归与诊断** | `dev240` 3 组配对（原生 4w vs `ultra-tbm rfam` 4w）增幅 **`≤ 10%`**；`dev60` & `dev240` 规范化 `hit17.tsv`、`canonical.json` 及 `dev2171` 投影（含空命中）逐字节一致；另交 `--timeF1` 诊断表（含 `s2800` 对照） |
| **审计闭环** | 全量 `SHA256SUMS` 100% 通过、全部 `TIMING_LOCK` 窗口 **0 重叠**、`classify`/`pack` 互斥归因各自 **`≥ 90%`** |
