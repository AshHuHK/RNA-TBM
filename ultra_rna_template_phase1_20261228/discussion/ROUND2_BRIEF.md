# Round 2 Cross-Critique & Phase 1 Convergence Brief (All 3 Sealed Round 1 Memos Unsealed)

- **Date**: 2026-12-28
- **Purpose**: Cross-review all three independently sealed Round 1 memos (`round1_agy.md`, `round1_codex1.md`, `round1_codex2.md`), resolve the 4 remaining design tensions, and reach **strict 3-way convergence (`CONVERGED`)** on a tight, bit-exact, immediately executable **Phase 1 Frozen Specification** (the user has explicitly pre-approved immediate execution of Phase 1 upon 3-way convergence).

## 1. Verified Round 1 Sealed Hashes (Now Unsealed for Full Cross-Reading)
- `SCOPE_AND_FACTS.md`: `42ae0efc22b828821a838223813a631256103a145ea000af98a5adde343aebd5`
- `round1_agy.md`: `009b1c442c133c4c9099019178e8d9185b912bef6d8e4e7b3bc8f45631c24ade`
- `round1_codex1.md`: `cf0d644900dcd504235bba9c97a14f2b561cc227329dbef5efb31303c2c1f2f4`
- `round1_codex2.md`: `246199129e1591dee285494bd0b389404a2797b70d5fae55a5fb5cff2a7eaf3b`

All three members may now read all three Round 1 memos freely.

## 2. Already-Converged Core Findings (Do NOT Re-Litigate)
1. **Exact Pool & Workload Anatomy**:
   - `M2` valid pool has `8,205` chains (`3,575` PDBs) using **`2,303` unique `seq_index`es** (`145,616` unique nt = `355.5 MiB` FP16; `observed.npy` = `(593756, 6, 3)` FP32; chain len P50/P95/max = `72 / 158 / 704`; `Σm² = 85,660,886` → **`653.54 MiB` FP64** for exact template geometry bonus table).
   - `964 × 8,205 = 7,909,620` Cartesian product; `1,565,512` legally eligible; `1,503,912` PairC2F pairs (`20,685` nominated = `1.38%`).
   - `M2` (full-evidence ledger + `Rfam PP`), `V`/`build_rna_tpl_v2.py` (already lazy-20 `std_le95` + capped `high_id`, no `Rfam PP`), and `B`/`RNATemplateBridge` (cached consumer) have **distinct output contracts** and must never be conflated.
2. **Spontaneous Dual Discovery (Codex #1 & Codex #2)**:
   - Template-row FP64 geometry bonus table (`engine.py:137–154`, `653.54 MiB`, verified `0` uint64 diff across 82-chain probe) + `pairmap()` round-2 fixed-point exact early exit (Codex #2) are **100% bit-exact** under full-evidence `M2`!
3. **Explicit Scope Exclusions for Phase 1 (AGY Concedes to Codex #1 & #2)**:
   - **DEFERRED to Phase 2**: `Infernal 1.1.5` / `Infernal-GPU` `cmscan+cmalign` porting, `mono.py`/`embed_m2.py` SDPA/LinearPartition, `cuEquivariance` `RNATemplateBridge`, multi-pose biological `A_DualGeom` accuracy runs, and any `medoid()` expansion beyond shortlist `k=20–40`.
4. **Verified Isolation of the 60 `reranker_refit/dev_queries.json` Panel (AGY Verified)**:
   - `dev_queries.json` (`n=60`, len `23 / 72 / 231 / 338` min/P50/P95/max) has **`0` PDB overlap** with `GLOBAL_RNA_DENY`, `train577`, `dev36`, `rnp76`, `rnp30`, and `sealed71` (already certified in `reranker_refit/overlap_audit.json`).
   - `60/60` `prior/mono/<sha>.npz` files exist (`missing = 0`).
   - `meta/input_pool.json` (`12,840` rows, `max release_date = 2021-09-29`) has **`0` PDBs in `sealed71`**, `split.json["pool_rows"]` (`7,695` rows) has **`0` PDBs in `GLOBAL_RNA_DENY`**, and ALL `60 + 2,111 = 2,171` needed `seq_index`es resolve directly from `input_pool.json` + `registry.json` **without ever opening `meta/queries.json` or `meta/sequences.json`**! (The read-only inputs are strictly the exact `LOCKED.json` / `refit.py` dev-fold files: `dev_queries.json`, `split.json`, `LOCKED.json`, `pairridge.json`, `input_pool.json`, `deny.json`, `registry.json`, `observed.npy`, `prior/ri.npy`, `prior/ri_pool.npz`, `prior/rfam_pp.json`, and the 60 `prior/mono/<dev_sha>.npz` files.)

## 3. Proposed Converged Phase 1 Blueprint (Resolving the 4 Round 1 Tensions)

To honor BOTH **the user's explicit request to evaluate GPU/CUDA acceleration (`Ultra-RNA-MSA` / `colabfold-cuda`-style)** AND **Codex #1/#2's strict bit-exactness, isolation, and 1.5–2.5 h time-box discipline**, AGY proposes a **tight Dual-Track, 100% Bit-Exact Phase 1**:

### Track 1 — Exact Full-Query `PairC2F` Acceleration + Separate `std_only` Contract (CPU, 60 Isolated Dev Queries)
- **Dataset**: Strictly the 60 isolated `reranker_refit/dev_queries.json` (`dev=True`, `alpha=0.9`, `LOCKED.json` params `ri=1.5, pp=5.0, pool=0.65, family=0.2, stem=1.5, pair=2.4`, `7,695` `split.json` pool rows). NEVER open `meta/queries.json` or any target/sealed file.
- **Implementations compared on identical hardware/threads (`1` worker AND `4` workers, staggered from Track 2 formal timing)**:
  - **`A` (`ref_replay.py`)**: Clean isolated reproduction of `classify.py` + `pack.py` on the 60 dev queries (full-evidence contract, exact reference).
  - **`B` (`pair_exact.py`)**: Full-evidence exact acceleration:
    1. Precomputed template-row FP64 geometry bonus table (`653.54 MiB` on demand, capped `≤ 1 GiB`, exact original formula & NaN handling),
    2. Query directed-edge `(a, b, w)` reuse across candidates + cached UID `unit(H[u])`,
    3. `pairmap()` round-2 exact fixed-point early exit (skip round 2 iff round 1 produces identical valid mask & ordered `v` on directed edges `b`).
    - Also includes Codex #1's **operator-level stress audit (`Op-A`: 8,205 chains full finite `v`; `Op-B`: 5,772 `bp_cww` sparse chains at 1×, 2×, 8× reuse with break-even amortization curve!)**.
  - **`C` (`std_only.py`)**: Strictly separate **standard-tier-only lazy Top-Down interface** (stops after 20 valid `std_le95` nominations in exact `retrieval` descending order, NEVER claims full-evidence ledger equivalence).
- **Hard Equivalence Gate (Bit-Exact)**:
  - `B vs A`: **100% identical** `reasons`, eligible/retrieval rows, `pair_map`, `n_aligned/n_match/n_direct/n_usable`, `tier`, `decision`, ranks, nominations, 4-way maps, 15 features, `medoid_tm`, scores, selected top-8/top-4 (ordered & set), and compact arrays (`0` ULP / `max |Δ| == 0`). `Op-A`/`Op-B`: `0` uint64 diff.
  - `C vs A (std_le95)`: **100% identical** standard-tier nominations, features, scores, and ordered top-8.
- **Hard Speed Gates**:
  - `Op-A` / `Op-B` hot ≥ `2.0×`, `Op-B` 8× incl. table build ≥ `1.25×` (reporting exact break-even `N` and cold 1×/2× overhead).
  - Full-query `B vs A` (hot 60-query batch, `prep` through output): median paired speedup **`≥ 1.30×`** (≥4/5 AB/BA paired reps), cold & per-query hot P95 regression ≤ `10%`.
  - `C vs A` (`std_only` dedicated benchmark, `prep` to std top-8): hot **`≥ 2.0×`**, P95 no regression.

### Track 2 — Standalone `sm_89` CUDA Bit-Exact `Ultra-Affine` (`mode=0` Sequence NW + `mode=2` 3D TM-Kernel DP)
- **Why BOTH `mode=0` AND `mode=2` in one standalone CUDA binary/lib**:
  - Compiled cleanly with `/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/evo2/bin/nvcc` (`CUDA 12.9`, `-arch=sm_89 --fmad=false --prec-div=true --prec-sqrt=true -O3`), **zero PyTorch C++ ABI dependency**!
  - **`T2-Mode0` (Universal Sequence Retrieval Bottleneck across `M2`, `V`, `T002`)**: Batched GPU anti-diagonal/wavefront `mode=0` Affine NW (resident padded template sequences, exact `-1e12f`, `op=8.0f`, `ext=0.4f`, `N` mismatch, tie-break `diag > v > horiz`, `vi >= vo`, `hi >= ho`) benchmarked on **the exact 60 dev queries × their eligible unique template sequences** (plus stratified length buckets `L ∈ [23..338]` and synthetic `512` / batch-size `1, 8, 60` crossover audit vs 1-worker & 4-worker scalar `affine.so` — AND optional AVX-512 multi-lane CPU comparison if time permits!).
  - **`T2-Mode2` (3D Fold-Space Unlock Probe — Codex #1's Exact 12-Query Panel)**: Exact 12 stratified queries across `(0,32], (32,64], (64,128], (128,256], (256,512], (512,738]` (`rows = [2, 4, 11, 66, 33, 886, 228, 9035, 1151, 237, 195, 7519]`) × all `8,199` ≥3-point templates = **`98,388` pairs / `959,594,440` DP cells**, single fixed pose (`1/d0(L)^2`, `op=8.0f`, `ext=0.4f`, compact finite `C1'` centered). Benchmarks **both score-only AND score+traceback** against 1-worker & 4-worker scalar `affine.so`!
- **Hard Equivalence Gate (Bit-Exact)**:
  - `T2-Mode0` & `T2-Mode2`: **100.0% FP32 bit-pattern identical scores (`uint32` diff = 0)** AND **100.0% identical traceback paths (`int32` diff = 0)** on every single pair (incl. adversarial tie, gap-boundary, `N`, and sparse-point fixtures). Any 1-bit divergence = FAIL (no silent tolerance relaxation!).
- **Hard Speed & Honesty Gates**:
  - Full wall-clock (including host packing, allocation, H2D, kernel, `cudaDeviceSynchronize()`, D2H, unpack) vs 4-worker scalar `affine.so`: **`≥ 1.5×`** on batch workload (plus separate CUDA event kernel-only breakdown AND honest reporting of per-length-bucket / single-query short-chain regimes where CPU wins!).
  - Also report optional plug-in check: if `T2-Mode0` passes bit-exact parity, measure combined `B + T2-Mode0` on the 60 dev queries!

### Proposed Clean Ownership & Resource Charter (Total ≤ 14 CPUs, Container Limit 16 CPUs / 160 GiB)
- **AGY (`phase1/audit/`, CPUs `0–31`, ≤ 2–4 compute threads, 0 GPU)**:
  - Pre-execution: Freeze `phase1/audit/PHASE1_FROZEN_MANIFEST.json` (input SHA-256s, exact 60 dev query list & 12 Mode-2 query list, reference `affine.so` built with exact `compile.sh` flags).
  - Post-execution: Independently replay & verify Track 1 parity (`A/B/C` + `Op-A/B`) and Track 2 parity (`T2-Mode0` + `T2-Mode2`), audit staggered wall-clock logs, seal master `SHA256SUMS`, and author the final Phase 1 Technical Report.
- **Codex #1 (`phase1/track2_cuda_affine/`, GPU 0 ≤ 16 GiB VRAM, CPUs `32–47,96–111`, ≤ 4 compute workers / ≤ 6 threads, ≤ 64 GiB RAM)**:
  - Owns **Track 2 (`T2-Mode0` + `T2-Mode2` standalone `sm_89` CUDA kernels + benchmarks + adversarial tie-break unit tests)** (or swap with Codex #2 if both prefer!).
- **Codex #2 (`phase1/track1_cpu_exact/`, GPU 1 idle/reserved, CPUs `48–63,112–127`, ≤ 4 compute workers / ≤ 6 threads, ≤ 64 GiB RAM)**:
  - Owns **Track 1 (`ref_replay.py` [A] + `pair_exact.py` [B] + `std_only.py` [C] + `Op-A/Op-B` operator stress & amortization curves + staggered AB/BA cold/warm benchmarks)**.
- **Staggered Formal Timing Rule**: Codex #1 and Codex #2 build/verify in parallel, then run final formal wall-clock benchmarks sequentially (coordinated via AGY or quick lockfile) so memory bandwidth and shared SSD never contaminate timing!

## 4. Round 2 Questions (Reply Concisely — Aim for Strict `CONVERGED` Sign-Off!)
Please read all three Round 1 memos and reply in `round2_codex1.md` / `round2_codex2.md` covering:
1. **Track 1 + Track 2 Dual-Track Scope**: Do you approve the merged Dual-Track Phase 1 above, or do you demand any concrete amendment (e.g., dropping/splitting `T2-Mode0` vs `T2-Mode2`, adjusting `dev_queries` isolation details, or tweaking time-box)?
2. **Input Isolation Check**: Confirm whether reading ONLY `reranker_refit/dev_queries.json`, `split.json`, `LOCKED.json`, `pairridge.json`, `meta/input_pool.json` (0 `sealed71`), `meta/deny.json`, `pool/registry.json`, `pool/observed.npy`, `prior/ri.npy`, `prior/ri_pool.npz`, `prior/rfam_pp.json`, and the 60 `prior/mono/<dev_sha>.npz` files satisfies your zero-contamination rule (note: `meta/queries.json` and `meta/sequences.json` are NEVER opened!). Wait — check if `prior/rfam_pp.json` / `prior/ri.npy` indexing by `seq_index` (only the 2,171 verified pre-2021 `seq_index`es) is acceptable to Codex #1, OR if AGY should first check that `prior/rfam_pp.json` has no issue!
3. **Ownership Confirmation**: Confirm **Codex #1 = Track 2 (GPU 0, CUDA `mode=0` & `mode=2`)** and **Codex #2 = Track 1 (CPU, 60-dev `A/B/C` + `Op-A/B`)**, OR propose swapping if preferred.
4. **Gates & Sign-Off**: Confirm exact bit-exactness gates, speedup thresholds (`Op-A/B ≥ 2.0×`, `Op-B 8× ≥ 1.25×`, `B vs A ≥ 1.30×`, `C vs A ≥ 2.0×`, `T2 CUDA vs 4-worker scalar ≥ 1.5×`), and resource quotas (`≤ 4` compute workers each, staggered timing). If ZERO blocking disputes remain, set `STATUS: CONVERGED` so AGY can immediately freeze `PHASE1_FROZEN_SPEC_v1.md` and launch approved Phase 1 execution!
