# Ultra-RNA-Template Phase 3 收敛草案（`PHASE3_CONVERGENCE_CANDIDATE_v1`）

> **状态**：Round 2 交叉复核与签字版（由 AGY 综合 `round1_p3_codex1.md` 与 `round1_p3_codex2.md` 独立共识并统一 6 处命名/门槛细节；**仅在三方 `CONVERGED` 且用户明确批准后方可启动 `phase3_exec/` 实施**）。

---

## 1. 三方独立核算已锁定的核心事实（修正原简报）

1. **`B2` 分类三波流量与 Amdahl 上界**：
   - `path0` 总调用为 `71,991`（R0）+ `70,341`（R1）+ `54,858`（R2）= `197,190` 次；另 `pack` 阶段 `views` 直接比对 `1,218 × 3 = 3,654` 次，合计 **`200,844` 次 `mode=1`**。
   - 仅计 `classify` 三波（`193,586–194,933` 张矩阵，`1.606–1.733G` 格），有效 FP32 矩阵载荷为 **`6.422–6.932 GB`**（乐观 H2D `259–280 ms`），回传路径 `65.7–66.2 MB`；按 4w 动态 `5.241 s`（分类均摊 `3.867 s`、非分类 `1.374 s`），仅替换 DP 乐观下限为 **`2.67–2.86 s`**。**正式否决**将 `4w <2.5 s` 或 `1w <7 s` 作为本轮硬承诺。
   - `pack_s`（1w `4.045 s` / 4w 累计 `3.804 s`）**不含** `.npz` 压缩写回与重读（那两部分已在 `intermediate_s = 0.725 s` 与 `write_s = 0.867 s` 中），而是包含重复 `prep/retrieve`、1,218 候选 `views`、`features`、`medoid` FP64 SVD 与 `compact.fill`。
2. **`INFERNAL 1.1.5` `cmscan --rfam --cut_ga --toponly` 真实过滤语义**：
   - `Rfam.cm`（4,178 模型）由 **3,831 个普通 CM（`F1 = 0.06`）+ 347 个零碱基对 HMM-only（`hmmF1 = 0.02`）** 组成，均走 `p7_SSVFilter_longtarget`（带字节量化饱和与偏移）；`--rfam` 下 F1 不依赖 Z，正链每条有效搜索空间为整数 `Zq = 4,178 × Lq`。
   - 本机 `dev240` 日志显示 125 nt 的 `s2800` 单条即耗 **`9.27–9.56 s`**（已通过 SSV 产生 187 普通 + 8 HMM-only 窗口及 8 个 CYK 后包络，最终 0 命中）。在未测清 F1 vs 后级耗时占比前，**正式暂缓**独立 GPU SSV 核与改版 `cmscan`，仅做轻量 `--timeF1` 诊断归因。
3. **与 `ultra_rmsa`（commit `336e8f4`）的借鉴与明确不照搬边界**：
   - **借鉴**：独立可安装 Python 包（`pyproject.toml` + console entry point）、类型化配置 dataclass、子命令解耦、独立建缓存命令、`StageTracer` 单调计时、完整单测/安装测试。
   - **明令禁止照搬**：禁止像 `ultra_rmsa/auto_engine.py` 那样按质量指标（`fastNf`）静默跨契约回退；禁止共用输出前缀导致前次产物残留；禁止硬编码个人/其他集群绝对路径（如 `riboseek`）；禁止 CPU-only 路径导入 CUDA / Torch；禁止静默丢弃 A3M 插入或混用 `std_only` 与 `full_evidence` 类型。

---

## 2. 统一优化入口规范：`ultra_rtbm`（CLI `ultra-tbm`）

在 `RNA-TBM` 仓库下新增可安装 Python 包 `ultra_rtbm/` + `pyproject.toml`（console script：`ultra-tbm`），**零硬依赖 CUDA / Torch / `riboseek`**，原生库按能力探针延迟加载，通过资产清单与相对路径/环境变量解析，运行期通过唯一 `run_id` 隔离并原子落盘 `run_manifest.json`（含请求/解析后端、回退原因、工具/库 SHA-256、输入/输出摘要与 `StageTracer` 分段耗时）。

### 2.1 CLI 子命令与正交契约（强防误用）

| CLI 命令 | 输出契约（固定/必填） | 允许的 `--mode` | 允许的 `--backend` | 等价性与硬约束 |
|---|---|---|---|---|
| `ultra-tbm search --contract full_evidence` | `FullEvidenceV1`（**必填**，禁止简写歧义） | `exact`（唯一允许） | `auto`, `cpu-exact`, `cpu-ref`（实验后端仅显式指定且独立标注） | 37 数组（`9,754,681` 元素）+ 60 JSON + 180 文件对冻结 `A` **0 位差**；4w 默认动态派发 |
| `ultra-tbm search --contract std_only` | `StandardV1`（**必填**） | `exact`（唯一允许） | `auto`, `cpu-exact`, `cpu-ref` | 9 数组（`540,380` 元素）top-8 对冻结 `S` **0 位差**；禁止传入 full 消费端 |
| `ultra-tbm rfam` | `RfamEvidenceV1` | `exact`（唯一允许） | `auto`, `infernal-cpu` | 原生 1w / 4w `--cpu 0` 精确分片；17 列、顺序、RF/PP、`sto_id` 投影与空命中全一致 |
| `ultra-tbm search3d` | `GeometryV1` | `deterministic`（唯一允许） | `auto`, `cuda`, `cpu4` | `P=4×I=3` 确定性单侧 Jacobi SVD；GPU vs CPU4 175.1M 路径点 0 差，`max \|ΔTM\| ≤ 1e-5` vs NumPy 独立裁判 |
| `ultra-tbm build-cache` | `CacheManifestV1` | — | `cpu` | 独占同键锁构建不可变只读 mmap 缓存，临时校验后原子发布；严禁含查询答案 |
| `ultra-tbm inspect` | `InspectReportV1` | — | `cpu` | 资产/工具/ABI/SHA-256 诊断 + `--verify-cache` 缓存完整性校验，不做检索 |

- **`--backend auto` 硬规则**：仅允许在**同一输出契约、同一数值模式、已通过验收**的实现之间选择（例如 `search` → `cpu-exact`；`search3d` 在有可用 `sm_89` GPU 0 时选 `cuda`，无 GPU 时选 `cpu4`）。**显式指定不可用后端、缺失必需输入（例如仅提供 FASTA 却无日期/资格/Ri/PP/先验）、契约冲突或请求未开放的近似模式时一律非零退出报错，绝不静默降级。**
- **Python API**：暴露强类型入口 `RTBMEngine`（持有只读 mmap 与可控工作池，支持批处理与上下文管理器清理）及分离方法 `search_full()`、`search_std()`、`rfam()`、`search3d()`；外部与 `ultra_rmsa` / `Protenix v0.5.0` 仅通过带版本、查询哈希与列映射的显式适配器交换数据，不隐式触发 MSA 搜索。
- **借用视图 vs 独立副本生命周期**：公共高层 API 默认返回安全独立副本或落盘句柄；高吞吐接口（如 `search3d` / CUDA v2 底层）以显式上下文管理器返回只读借用视图并绑定租约与代际号，租约未释放前拒绝复用、扩容或销毁；借用视图与独立副本计时严格分列报告。

### 2.2 不可变只读 mmap 缓存规范（`build-cache`）

- **缓存内容**：仅限当前授权开发折 `7,695` 允许池行的三大只读表（FP64 几何 `580,821,616 B` + 邻接 `72,602,702 B` + UID 单位向量 `661,601,280 B` = **`1,315,025,598 B`**）+ 茎块、有效/直接掩码、池行号与 `int64` 相对偏移；严禁存进程指针、查询答案或把 `8,199` 几何库与 `7,695` 允许行混放。
- **缓存键**：覆盖冻结清单 SHA-256、原始资产哈希、折/排除策略、构表与归一化源码哈希、布局版本、字节序/dtype 与编译器浮点标志；单写者锁构建、全校验后原子重命名，破损/截断/越界/旧版直接拒绝。
- **实测口径**：分列报告 `build_s`、`verify_s`、`mmap_s`、`first_touch_s`、`cold_single_query_s`、`cold_4w_batch_s`、`warm_batch_s`、RSS/PSS 与回本批数（不清空系统页缓存并明确标注）。

---

## 3. Phase 3 范围切分：P0 必做闭环 vs P1 可否决探针 vs Phase 4 延期

### P0（必做，约 100–120 分钟双轨可审计闭环）
1. **统一可安装包 `ultra_rtbm`（`ultra-tbm`）+ 完整负测与离线安装测试**：仓库外干净目录 `pip install --no-build-isolation --no-deps -e .` 后 CLI 与 Python API 均可直接运行，CPU-only 环境零 CUDA 导入。
2. **只读 mmap 缓存 + `B2` 动态 4w / `C2` 接入**：
   - 同时实施 `classify_s` 与 `pack_s` 细粒度互斥埋点（须解释 ≥90% 耗时：拆出 `prep`、`pre_u`、`corridor`、R0/R1/R2 `affine`、`scatter`、`nominate`、`views`、`features`、`medoid`、`fill`）+ **可逆零差 `q` 复用**（消除 `pack.py` 重复 `prep`，保留全部断言与中间落盘重读）。
3. **独立 `search3d`（GPU 0 + CPU4 参考）接入 `ultra_rtbm`**：复用 Phase 2 已认证 `librigid_gpu.so` / `librigid_cpu.so`，补齐输入来源/坐标索引校验与借用租约测试。
4. **原生精确 `rfam` 接入 + 轻量 `--timeF1` 诊断**：P0 严格保留原生 4w `--cpu 0` 精确分片作为唯一 exact 后端；另加一次只读 `cmscan --timeF1` 诊断日志剖析 `dev60` / `dev240`（含 `s2800` 后级耗时），为 Phase 4 决策提供实证。

### P1（仅在 P0 全部过线且时间/预算充裕时运行，可否决，绝不阻塞 P0）
- **单 GPU 所有者 `mode=1` 分波探针（Track 3A）**：在 P0 归因确认 `classify` 内 `affine` 占比值得加速后，单进程复用已认证 `libultra_affine_v2.so` + 双 224 MiB 连续锁页槽做 1w（及可选 3 生产者 + 1 GPU 提交者）受控试验，记录每波真实矩阵数、格数、H2D/纯核/排队等待与零位差。
- **晋级条件（缺一不可）**：全量 37 字段 + 60 JSON 0 位差 + 4w 动态端到端配对中位 **`≥ 1.25×`**（vs P0 CPU 动态 `B2`）、`≥ 4/5` 胜、冷批与热键 P95 均不回退；否则严格保留为实验探针记录，不切换默认后端。

### DEFER 至 Phase 4（本轮明确不做）
- 16-lane AVX-512 `mode=1` 第二套 CPU 实现（视 P0 归因与 P1 GPU 探针结果再决定是否启动）；
- 跨进程持久化 GPU daemon；
- 独立 GPU SSV 预筛核与隔离版 `cmscan` 位图跳过补丁（视 P0 `--timeF1` 诊断结果决策）；
- 近似检索模式；
- 冻结 `val39` / `POST22_47` 上基于 `Protenix v0.5.0` 的 3D 模板重排生物学精度评估（须单独审批与冻结基线，禁止与本轮零漂移工程基准混为一谈）。

---

## 4. 双轨分工、锁纪律与硬验收门槛

- **目录与唯一写入者**：新建隔离执行树 `phase3_exec/`（绝不动 Phase 1/2 冻结目录）；
  - **Track 3A（Codex #1，GPU 0 ≤16 GiB，CPU `32–47,96–111`）**：独占维护 `phase3_exec/track3a_geom_and_gpu/`（`search3d` 适配层、CUDA 缓冲租约与验证、以及可选 P1 单所有者 `mode=1` GPU 探针）。
  - **Track 3B（Codex #2，CPU `48–63,112–127`，`CUDA_VISIBLE_DEVICES=""`）**：独占维护 `phase3_exec/track3b_pkg_and_cpu/`（`ultra_rtbm` 包骨架/CLI/配置/测试、`build-cache` mmap 缓存、`B2/C2` 接入与 `classify/pack` 归因 + `q` 复用、原生 `rfam` 接入与 `--timeF1` 诊断）。
  - **AGY**：维护 `phase3_exec/audit/`（冻结接口契约与清单、`TIMING_LOCK` 创建）、将 3A 适配器合入最终 `ultra_rtbm` 集成树并做独立审计、离线安装复测、封存 `MASTER_PHASE3.sha256`。
- **共享独占锁**：唯一锁 `phase3_exec/audit/TIMING_LOCK`（父进程持 `flock` 至全部子进程退出；另一轨在锁窗内严禁编译/自测/压缩/大文件 I/O）；两轨均限 `≤4` 计算 worker、`≤6` 总线程、`≤64 GiB` RSS、BLAS 单线程。

### 硬验收门槛（P0）

| 验收项 | 量化硬门槛 |
|---|---|
| **安装与负测** | 仓库外全新目录可安装，CLI/API 同路由，CPU-only 零 CUDA 导入；错误契约、缺失字段、不可用显式后端、损坏/陈旧缓存、过期借用租约、并发构缓存全部按预期拦截 |
| **端到端零位差** | `full_evidence`（1w/4w）：37 字段 `9,754,681` 元素 + 60 JSON + 180 文件对 Phase 1 `A` **0 位差**；`std_only`（1w/4w）：`540,380` 元素对 `S` **0 位差**；39 项对抗测试全过 |
| **包装零退化** | 同场 3 冷 + 1 预热 + 5 热交替配对（对比同调度 Phase 2 直调 `B2/C2`）：热批中位与热键 P95 增幅均 **`≤ 10%`** |
| **mmap 缓存默认启用门** | 默认启用须同时满足：**4w 冷全批配对中位 `≥ 1.20×`**（相对无缓存）且**全新进程单键冷启 `≤ 无缓存 75%`**且热态不退化（`≤ 10%`）；未达标则降级为显式 `--cache-dir` 可选项并如实报告磁盘吞吐 |
| **独立 `search3d`** | `12×8,199` 5 个结果数组逐字节一致、175,130,640 中间路径点 0 差、171 探针全过、`max \|ΔTM\| ≤ 1e-5`（vs NumPy）；常驻 API 热全批（借用口径）中位 **`≤ 165 ms`**、P95 **`≤ 185 ms`**、相对同场 CPU4 **`≥ 20×`**；独立副本与冷 CLI 另列 |
| **原生 `rfam` 回归与诊断** | `dev240` 3 组配对（原生 4w vs `ultra-tbm rfam` 4w）增幅 **`≤ 10%`**，且 `dev60` & `dev240` 规范化 `hit17.tsv`、`canonical.json` 及 `dev2171` 投影 100% 逐字节一致；另交 `cmscan --timeF1` 诊断表 |
| **审计闭环** | 所有 `SHA256SUMS` 100% 通过、全部 `TIMING_LOCK` 窗口 **0 重叠**、`classify`/`pack` 归因覆盖率 `≥ 90%` |
