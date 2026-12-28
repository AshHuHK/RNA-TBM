# Ultra-RNA-Template 第四阶段总报告：GPU 零误差分类、Rfam 动态微批调度与 B2 Pack 五因素优化（`ultra-rtbm 0.4.0`）

**日期**：2026-12-28  
**协同机制**：`AGY × Codex #1 × Codex #2` 三方防锚定收敛（`CONVERGENCE_SIGN_OFF.sha256` 4/4 PASS）  
**独立审计结论**：**`OVERALL PASS`**（`22,721 / 22,721` 项 SHA-256 全部通过；`52 / 52` 个计时锁窗 0 重叠；`ultra-rtbm 0.4.0` 干净离线安装 + `31 / 31` 单元测试 + CPU/GPU 端到端 CLI 全量字节一致）

---

## 1. 一眼看懂三项核心结论

第四阶段直击第三阶段互斥剖面定位到的最后三大硬瓶颈，在**绝对零位差（0 bit diff）**与**严格防漏/互斥锁窗**前提下逐项验收：

| 模块与负责轨道 | 核心突破与实测数据 | 默认门结论（`ultra-rtbm 0.4.0`） |
|---|---|---|
| **Track 4A：GPU 0 常驻 UID 级精确 `classify`**（`Codex #1`） | • **0 位差**覆盖全部 **193,942 个矩阵**（`1,689,777,235` 个 FP32 单元、`16,457,799` 回溯位置）及 60 键 37 字段 180 文件<br>• 资产常驻 GPU（`585.2 MB`）+ UID 级 `sp` 上传（`520.8 MB`，较 `6.76 GB` 砍掉 **`12.98×` PCIe**）：H2D **`22.76 ms`** + 三波 GPU 计算 **`126.21 ms`** + D2H **`1.82 ms`**<br>• 合规 3 路 GPU（严格 `≤6` 线程）对比动态 4w CPU：**热批 `4.420 s` vs `5.352 s` = `1.1763×`（5/5 胜）**；**冷批 `7.977 s` vs `8.397 s` = `1.1119×`（3/3 胜）**；**单键 P95 尾延迟 `1,087.1 → 457.4 ms`（直降 `-57.93%`！）** | **`EXPLICIT_EXPERIMENTAL_ONLY`**：默认 `auto` 保持 `cpu-exact`（受 6 线程上限只能开 3 路 CPU 生产者，端到端 `1.1763×` 未达 `≥1.25×` 自动默认门槛）；通过 `--backend cuda-exact` 显式开放，适合重视单键尾延迟的场景。 |
| **Track 4B-1：`Rfam` 双向动态微批调度**（`Codex #2`） | • 64 条最短键实测额外进程启动税 **`94.84 ms`/进程**（65 次额外启动摊到 4 槽约 `1.541 s`，已全含在墙钟中）<br>• 安装后 CLI 3× AB/BA/AB 4 进程配对：**`dev240` `17.177 → 13.896 s` = `1.2291×`（3/3 胜）**；**`dev60` `12.680 → 11.946 s` = `1.0612×`（3/3 胜，不仅无回退反而快 6.1%！）**<br>• 1 进程无空槽可补，继续默认 `static`；16 次运行 × 4 件输出（含 172/35 空键）与 Phase 2 逐字节一致，364/364 动态日志与异常取消测试全通过 | **`DEFAULT PASS（4w 默认 dynamic，1w 默认 static）`**：已合入 `ultra-tbm rfam` 默认路径，支持 `--schedule static\|dynamic` 显式覆盖。 |
| **Track 4B-2：`B2 pack` 五因素零位差优化**（`Codex #2`） | • 32 种（`2^5`）全因子消融（`5,760` 文件）+ 30 批端到端（`5,160` 文件）对 Phase 1 `A`/`S` **0 位差**<br>• 独立 `pack` 净时：**`3.252 s → 2.397 s` = `1.3571×`（直降 `-26.31%`）**（`uid -481 ms`、`nominate -251 ms`、`medoid -117 ms`、`features -18 ms`、`fill -12 ms`）<br>• 端到端 5× 配对：**1w 热批 `-4.92%` / P95 `-6.87%`**；**4w 热批 `-1.70%` / P95 `+1.38%`**（远优于 `+3%` 门限）<br>• 完整保留独立 CPU `m3` 重放断言（1,218 次/批）与精确 NumPy FP64 SVD，篡改映射必触发断言 | **`DEFAULT PASS（五因素默认全开）`**：已合入 `ultra-tbm search --contract full_evidence` 默认路径，支持 `--pack off\|all\|...` 显式覆盖。 |

---

## 2. AGY 独立全量审计摘要（`AGY_INDEPENDENT_AUDIT_P4.json`）

1. **SHA-256 哈希核验**：**`22,721 / 22,721`** 全绿（Phase 1 冻结 8 + Phase 2 冻结 4 + Phase 3 总封存 28 + Phase 4 签收 4 + Phase 4 冻结 25 + Track 4A `10,239` + Track 4B `12,413`）。
2. **互斥硬件锁窗**：Track 4A（15 窗）与 Track 4B（37 窗）合并共 **52 窗**，UTC 时间重叠数为 **`0`**。
3. **`ultra-rtbm 0.4.0` 干净外部离线安装与全链路验真**：
   - 纯 CPU 环境导入 `ultra_rtbm`、`geom3d_adapter`、`gpu_classify_adapter`：**零 CUDA / Torch 加载**；
   - 单元测试：**`31 / 31` 全部通过（0 skipped）**；
   - 端到端 CLI：`full_evidence`（默认 `cpu-exact` + 默认 `mmap` + 五因素 `pack`）`6/6` 字节一致；`std_only` `2/2` 字节一致；`rfam 4w`（默认 `dynamic`）与 Phase 2 哈希逐字节一致；GPU 0 显式 `--backend cuda-exact`（零额外环境变量）`6/6` 字节一致；非法组合（`std_only + cuda-exact`、无 GPU 强开 `cuda-exact`）均明确报错拦截；`search3d --backend auto` 5/5 数组与 Phase 2 逐字节一致。

---

## 3. 核心产物路径索引

- 英文完整技术报告：`work_ultra_rna_template_20261228/ULTRA_RNA_TEMPLATE_PHASE4_FINAL_REPORT_20261228.md`
- 独立审计报告与封存总清单：`work_ultra_rna_template_20261228/phase4_exec/audit/{AGY_INDEPENDENT_AUDIT_P4.json, MASTER_PHASE4.sha256}`
- Track 4A 摘要与实证：`work_ultra_rna_template_20261228/phase4_exec/track4a_gpu_classify/{TRACK4A_SUMMARY.md, parity_track4a.json}`
- Track 4B 摘要与实证：`work_ultra_rna_template_20261228/phase4_exec/track4b_rfam_and_pack/{TRACK4B_SUMMARY.md, parity_track4b.json}`
- 统一包 `ultra-rtbm 0.4.0`：`work_ultra_rna_template_20261228/phase4_exec/integrated_ultra_rtbm_v04/`（同步推送至 `https://github.com/AshHuHK/RNA-TBM` 根目录）
