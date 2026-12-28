# Ultra-RNA-Template Acceleration: Neutral Scope & Host Facts Brief (Round 1)

- **Date**: 2026-12-28
- **User Directive**: Review [`Ultra-RNA-MSA`](https://github.com/AshHuHK/Ultra-RNA-MSA/) and `colabfold-cuda` / `MMseqs2-GPU` / `GTalign` / `cuEquivariance`-style GPU/CPU acceleration work, deeply discuss with Codex #1 & Codex #2 until **strict 3-way convergence** on whether and how our RNA Template pipelines can be accelerated, and **directly execute the converged Phase 1** once all 3 members sign off.
- **Anti-Anchoring Rule (Round 1)**:
  - Each member (`AGY`, `Codex #1`, `Codex #2`) MUST independently inspect the real local RNA template code, profiling numbers, and `ref_ultra_rna_msa/`, and write an independent Round 1 memo **without reading any other member's Round 1 memo**.
  - `AGY`'s `round1_agy.md` is sealed by SHA-256 (`ROUND1_SEAL_BEFORE_DISPATCH.sha256`) BEFORE Codex #1 / #2 are dispatched.

## 1. Verified Host Hardware & Software Inventory (This Node)
- **GPUs**: `2× NVIDIA GeForce RTX 4090` (24 GB VRAM each, SM 8.9 Ada Lovelace; `GPU 0` assigned to Codex #1, `GPU 1` assigned to Codex #2; ~21.6 GB free each).
- **CPUs**: `128-core Intel Xeon Platinum 8462Y+` with full **`AVX-512` (`avx512f`, `avx512bw`, `avx512vl`)** and `AVX2` (Codex #1 pinned to cores `32-47,96-111`; Codex #2 pinned to cores `48-63,112-127`).
- **Compilers & GPU Libraries**:
  - `nvcc` CUDA 12.9 (`V12.9.86`): `/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/evo2/bin/nvcc` and `.../envs/parnet/bin/nvcc`
  - `g++` (`/usr/bin/g++`), `cmake` (`/opt/conda/bin/cmake`)
  - PyTorch + Triton + cuEquivariance env (`/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/python`): `torch 2.7.1+cu126`, `triton 3.3.1`, `cuequivariance 0.9.0`, `cuequivariance_torch 0.8.0`, `scipy 1.17.1`, `gemmi 0.6.7` (`flash_attn` not installed, native PyTorch SDPA available).
- **Bioinformatics Binaries**:
  - `INFERNAL 1.1.5` (`cmscan`, `cmalign`, `cmsearch`, `cmfetch`, `cmpress`): `/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/RF2NA/bin/` (and `venv_rnacmap2/bin/`)
  - `MMseqs2`: `/inspire/ssd/project/sais-bio/public/xiangwenkai/GITHUB/workdir/MMseqs2/build/bin/mmseqs`
  - `ViennaRNA`: `/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/vienna/bin/RNAfold` (and Python bindings in `envs/vienna/lib/python3.12/site-packages`)

## 2. Read-Only Reference Codebases & Real Data Caches
All upstream paths below are **STRICTLY READ-ONLY** (all new work goes into `/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_ultra_rna_template_20261228/`):
1. **`Ultra-RNA-MSA` reference clone**:
   `/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_ultra_rna_template_20261228/ref_ultra_rna_msa/`
   (`README.md`, `reports/TECHNICAL_REPORT.md`, `rmsa-opt/`, `infernal-gpu-opt/src/`).
2. **`Stage M2` RNA Template Package (`m2_v1`, 964 queries × 8,205 templates = 1,503,912 pairs)**:
   - Code & profiling summary: `/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_rna_tpl_m2_20261225/step1_pool_and_t3/`
     (`STEP1_BUILD_SUMMARY.md`, `engine.py`, `affine.cpp`, `lcs85.cpp`, `classify.py`, `pack.py`, `refit.py`, `pp.py`, `rflibrary.sh`, `rftarget.sh`, `mono.py`, `embed_m2.py`, `parse_pool.py`, `compile.sh`)
   - Precomputed read-only assets in that dir: `pool/observed.npy`, `pool/registry.json`, `prior/ri.npy` (444 MB, 3,069 unique seqs / 181,623 nt FP16), `prior/ri_pool.npz` (30 MB), `prior/rfam_pp.json` (1.3 MB), `prior/mono/*.npz`, `rfam/Rfam.cm*` (311 MB + pressed indices), `meta/queries.json`, `reranker_refit/LOCKED.json`.
   - Step 2 Neural Bridge (`RNATemplateBridge` `tri_wrapper` / `pair_conv`): `/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_rna_tpl_m2_20261225/step2_bridge_and_audit/rna_template_bridge.py`
3. **`M2-v1.1` / `T002` RNA Template Builder**:
   - `/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_protenix_v1_0630_20261226/v2_clean/build_rna_tpl_v2.py`
   - `/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/RFM_github_repo/v1_0630_waveAB_rnamsa_t002_20261227/t002_native_rna_tpl/src/build_rna_tpl_t002_inner.py`
4. **`Stage T` Pure TBM & 3D Fold-Space (`A_DualGeom`, `val39` + `POST22_47`)**:
   - `/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/Stage_T_RNA_TBM上限突破自主探索总报告_20261225.md`
   - `/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_tbm_upperbound_20261225/scripts/tbm_geometry_ext.py` & `tbm_metrics.py`

## 3. Hard Compliance & Audit Boundaries
- **ZERO touch** on `2025H2` / `2026` / `sealed` / `lockbox` / `.parquet` files, `.claude/claude-mem`, `group_sync_20261218/`, or any frozen upstream directory.
- **ZERO `Protenix v1.0.0`** on PDB benchmarks (`v0.5.0` / `v2 <=2021-09-30` only if any 3D check is referenced).
- Every acceleration claim in Phase 1 MUST include:
  1. Controlled wall-clock comparison on the EXACT same real workload & hardware (`baseline` vs `optimized`, cold vs warm clearly separated, CPU/GPU resource pinning explicit).
  2. Strict mathematical / numerical equivalence contract (bit-identical where exact, or explicit max error + rank-1 / top-8 / top-4 set agreement + tie-break audit where FP arithmetic order changes).
  3. Honest failure/boundary audit (where GPU loses to CPU on tiny batches/short RNAs, where PCIe overhead dominates, etc.).

## 4. Open Technical Questions to Answer Independently in Round 1
Please address ALL 7 questions directly from code inspection (no hand-waving):
1. **True Bottleneck Anatomy (Offline Batch Build vs. Online Single-Query Inference vs. 10×–100× Library Scaling)**: Inspect actual Stage M2 / M2-v1.1 / Stage T scripts and quantify which stages dominate under each operating regime (do NOT assume MSA bottlenecks transfer blindly).
2. **Exact Transferability from `Ultra-RNA-MSA` & `colabfold-cuda` / `MMseqs2-GPU` / `GTalign` / `cuEquivariance`**: Which techniques transfer cleanly with high ROI, and which are traps or false economies for an 8,205-chain RNA PDB pool?
3. **Strict Equivalence vs. Approximate/Algorithmic Shortcuts**: Where can we get **100% mathematically equivalent** speedups (e.g., lazy top-down `classify.py`, AVX-512 / CUDA `affine.cpp` `mode 0/1/2`, GPU `RiNALMo` GEMM + `PairC2F`, `Infernal-GPU` / multi-CPU `cmscan+cmalign`), vs. where approximations (`Riboseek`/MMseqs Rfam prefilter, `LinearPartition`, RNA-3Di) introduce accuracy trade-offs requiring explicit fallback gates?
4. **Accuracy-Unlocking Acceleration**: Does accelerating `affine mode=2` (3D TM-kernel Kabsch-DP) + `medoid_tm` SVD unlock **full-pool 3D fold-space search (`A_DualGeom`)** or **`v8` local fragment search** that was previously computationally intractable on CPU? What is the real computational complexity and VRAM footprint?
5. **Exact Phase 1 Scope Proposal (Directly Executable Right After Convergence on This Dual-4090 Node)**: Propose a tight, high-impact, zero-bloat **Phase 1** deliverable executable in ~1–3 hours on this 2×4090 + 128-CPU node, with exact code modules, exact benchmark datasets (using existing frozen M2/T3 caches), and concrete PASS/FAIL gates (speedup + equivalence tolerances).
6. **Parallel Role Split (GPU 0 / GPU 1 / CPU Audit)**: Propose clean non-overlapping ownership across `Codex #1 (GPU 0)`, `Codex #2 (GPU 1)`, and `AGY (CPU/coordinator/independent verifier)` so Phase 1 executes smoothly with zero file collisions or GPU contention.
7. **Top 3 Engineering Risks / Potential Pitfalls** (e.g., tie-break drift in DP/SVD/argsort, `Infernal 1.1.3` vs `1.1.5` patch compatibility in `ref_ultra_rna_msa`, `cmscan` vs `cmsearch` directional semantics, CUDA `nvcc` 12.9 vs `torch 2.7.1+cu126` ABI mismatch, etc.).
