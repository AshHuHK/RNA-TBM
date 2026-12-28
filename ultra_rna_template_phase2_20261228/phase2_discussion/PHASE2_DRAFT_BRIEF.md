# Ultra-RNA-Template Phase 2 — Draft Specification & Fast Convergence Brief

- **Date**: 2026-12-28
- **User Directive**: Phase 1 (`CERTIFIED PASS`, pushed to `https://github.com/AshHuHK/RNA-TBM` commit `a0726cd`) is complete; user has explicitly authorized launching **Phase 2**.
- **Goal of This Single Focused Convergence Round**: Review AGY's fresh `cProfile` ground-truth evidence on Phase 1 `B`, ratify/amend the Dual-Track Phase 2 scope, ownership, strict bit-exactness / numerical tolerances, and staggered timing gates, and sign off `STATUS: CONVERGED` so we immediately launch Phase 2 execution!

## 1. Fresh Ground-Truth Micro-Profile of Phase 1 `B` (`6` Stratified Dev Queries, `L = [23, 34, 67, 104, 162, 338]`, `8,739` Chain Pairs, Total = `9.823 s`)

AGY profiled `ref_replay.engine()` + `pair_exact.attach(e)` (`alignall()`):
- **`#1` Bottleneck — `corridor()` = `4.396 s` (`44.8%`!)**:
  - `stem_skeleton_corridor_bonus` (`TBM/tbm_geometry_ext.py:193–271`): **`3.229 s` (`32.9%`)** — pure-Python nested loops calling `builtins.max` **2,143,323 times** and recomputing `math.exp(-0.5*(d/1.1)**2)` inside every stem-pair loop!
  - `tplgraph()` (`M2/engine.py:114`): **`1.117 s` (`11.4%`)** — `@lru_cache(512)` on a `7,695`-template pool suffers **96.3% cache-miss thrashing** (`8,418` misses out of `8,739` calls!), recomputing `extract_stem_blocks` over and over!
- **`#2` Bottleneck — `pairmap()` = `3.699 s` (`37.7%`!)**:
  - `align()` (`affine_ref.so` `mode=1` DP, `25,079` calls): **`2.000 s` (`20.4%`)**!
  - `np.add.at` (`16,340` calls) + `supported()` + `memmap.__getitem__` + Python glue: **`1.699 s` (`17.3%`)**!
- **`#3` — `pre_u()` (`q['h'] @ normalized[u].T` + mean-centering + `matrix`)**: `0.892 s` (`9.1%`).
- **`#4` — `prep()` (`mode=0` NW)**: `0.215 s` (`2.2%` of full-evidence `B`; much higher share `~20–30%` inside lazy `std_only` `C`).
- **Sum of `#1 + #2` = `82.5%` of ALL remaining runtime in `B`!** (Meanwhile in cold M2 builds, `Rfam cmscan+cmalign` was `#1` at `358.3 s` / `40.8%`.)

## 2. Proposed Dual-Track Phase 2 Scope (~1.5–2.5 h Total, Strict Resource Charter & `TIMING_LOCK`)

All upstream dirs remain **STRICTLY READ-ONLY**. All new work goes into `/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_ultra_rna_template_20261228/phase2_exec/`, reusing `phase1_exec/audit/` frozen inputs (zero touch on `meta/queries.json`, `meta/sequences.json`, or any `2025H2`/`2026`/`sealed`/`lockbox`/`.parquet` file).

### Track 2A — Codex #1 (`phase2_exec/track2a_cuda_v2/`, GPU 0 `≤ 16 GiB`, CPUs `32–47,96–111`, ≤ 4 compute workers / ≤ 6 threads, ≤ 64 GiB RAM)
**Mission: Complete `Ultra-Affine v2` (`mode=0/1/2` + Pinned Host Buffers) & Batched GPU 3D Fold-Space Engine (`Kabsch + mode=2`)**
1. **2A-1 · Reused Pinned Host Buffers (`cudaHostAlloc`) for `mode=0` & `mode=2`**:
   - Eliminate the `~425 ms` Python unpinned page-fault bottleneck uncovered in Phase 1 `mode=2` score+traceback (`6.21 ms` kernel vs `437 ms` wall-clock).
   - **Hard Gates**: **0 `uint32` score diff & 0 `int32` path diff** across all `19,728` `mode=0` and `98,388` `mode=2` pairs; **`mode=2` score+traceback full wall-clock `≤ 40 ms` (`≥ 25×` vs CPU4)** (and `mode=0` score+traceback `≤ 6 ms`, `≥ 40×` vs CPU4); clearly disclose cold pinned-pool allocation once vs warm steady-state!
2. **2A-2 · Bit-Exact Standalone CUDA `mode=1` Score-Matrix Affine DP** (`--fmad=false --prec-div=true --prec-sqrt=true`):
   - Extend `libultra_affine.so` (`v2`) to support batched general FP32 score matrices (`mode=1`, score-only AND score+traceback), benchmarked on a frozen AGY-projected `mode=1` score-matrix fixture drawn from real `dev60` `PairC2F` calls (covering all 4 length buckets + adversarial tie fixtures).
   - **Hard Gates**: **0 `uint32` score diff & 0 `int32` path diff** vs `affine_ref.so` `mode=1`; full wall-clock vs CPU4 scalar **`≥ 5×`** on batch score+traceback (with per-bucket & small-batch honesty).
3. **2A-3 · Batched GPU 3D Fold-Space Engine (`3×3` Closed-Form Kabsch + Iterative `mode=2`)**:
   - Couple our `0.53 ms/query` CUDA `mode=2` kernel directly in VRAM with a batched GPU FP64 `3×3` Kabsch superposition kernel (Horn quaternion / Jacobi SVD, handling proper rotation `det=+1` and missing/degenerate `<3`-point guards), running a **multi-pose iterative full-pool `12 × 8,199` (`98,388` pairs × `P` poses × `I` iterations, e.g. `4` deterministic fragment/global initial poses × `3` Kabsch-DP iterations)** benchmark!
   - **Hard Gates**: Strictly separate numerical tolerance gate (NOT falsely called bit-exact if FP64 SVD/rotation varies at `1e-6`, though deterministic pose init & TM-score agreement vs CPU `tbm_metrics.kabsch_rmsd + affine_ref mode=2` must satisfy `max |ΔTM| ≤ 1e-5` on non-degenerate pairs, with exact degenerate-case audit!) + full wall-clock speedup vs 4-worker CPU reference **`≥ 20×`** (measuring exact `ms/query` to scan all `8,199` 3D PDB chains!).

### Track 2B — Codex #2 (`phase2_exec/track2b_e2e_and_rfam/`, CPUs `48–63,112–127`, ≤ 4 compute workers / ≤ 6 threads, ≤ 64 GiB RAM + GPU 1 `≤ 16 GiB` for Infernal-GPU probe)
**Mission: End-to-End 0-Bit-Diff `B2`/`C2` (Crushing the `82.5%` `cProfile` Residual) + Cold-Build `Rfam` Acceleration (`INFERNAL 1.1.5` Exact Sharding + `Infernal-GPU V4` SM 8.9 Probe)**
1. **2B-1 · End-to-End 0-Bit-Diff `B2` (Full-Evidence) & `C2` (`std_only`) on 60-dev**:
   - Build on Track 1's verified `ref_replay` / `pair_exact` / `std_only` (`1` worker & `4` workers, same 60-dev frozen inputs):
     - Precompute all `7,695` `tplgraph` stem blocks once (killing `@lru_cache(512)` 96.3% miss rate!);
     - Implement strict `-fno-fast-math -ffp-contract=off` C++ `pair_c2f_exact.so` covering:
       1. Exact `stem_skeleton_corridor_bonus` (precomputed 5-point Gaussian constants matching Python `math.exp(-0.5*(d/1.1)**2)` bit-for-bit, exact `FE_TONEAREST` banker's rounding matching Python `round()`, exact DP tie-break `>=`),
       2. Exact `pairmap()` loop (C++ ordered FP64→FP32 scatter accumulation matching `np.add.at` + round-2 fixed-point exit + direct call into `affine_ref.so` `mode=1`, eliminating Python `memmap.__getitem__` & `np.add.at` overhead!),
       3. Plug in Phase 1's verified `libavx512.so` (`mode=0`, 0-bit diff!) for `prep()` (keep `B2` pure-CPU reproducible with zero GPU requirement!).
     - **Hard Gates**: **100.0% 0-bit diff** (`B2 vs A` across ALL 37 arrays / `9,754,681` elements + `60` JSONs; `C2 vs S` across all `540,380` std-tier elements + 14 adversarial checks); **`B2 vs A` hot 60-dev median `≥ 3.5×` (1w & 4w)** (target `~4×–7×`, i.e., `22.5 s → ~3–5 s` on 4w!) and **`C2 vs S` hot `≥ 10×` (1w) / `≥ 8×` (4w)**; cold & P95 non-regression!
2. **2B-2 · Exact Sharded `Rfam` (`INFERNAL 1.1.5` `cmscan` + Family-Parallel `cmalign`)**:
   - Benchmark on AGY-frozen `dev60` FASTA (`60` isolated dev queries) AND a stratified `240`-seq FASTA slice from `dev2171_uid_map.json` against exact `--cpu 1` sequential `cmscan + cmalign` (`rfam/Rfam.cm`), using `4` single-threaded workers (`cmscan` sharded by sequence preserving original order; `cmalign` parallel by Rfam accession).
   - **Hard Gates**: **100.0% byte-identical hit table (17 cols), `RF`, `PP`, `match_col`, quantized `pp`, and exact agreement with `dev2171_rfam_pp.json`**; 4-worker speedup **`≥ 2.8×`** on the 240-seq panel (plus honest reporting on the smaller 60-seq panel!).
3. **2B-3 · Time-Boxed (≤ 30 min) `Infernal-GPU V4` (`sm_89`) Feasibility & Parity Probe on GPU 1**:
   - Build `ref_ultra_rna_msa/infernal-gpu-opt` (`CMAKE_CUDA_ARCHITECTURES=89`, `CUDACXX=.../evo2/bin/nvcc`) inside `phase2_exec/track2b_e2e_and_rfam/infernal_gpu_build/`.
   - Run an honest controlled probe on GPU 1 with `dev60` queries against a well-defined subset of `Rfam.cm` (e.g., all Rfam CMs that hit `dev60` + top-100 Rfam CMs, or full `Rfam.cm` if fast enough within 30 min!), explicitly measuring build feasibility, `cmsearch` vs `cmscan` hit/E-value parity, cold vs warm GPU overhead, and a clear GO/NO-GO recommendation on GPU `Rfam` for RNA templates!

### Independent Audit & Integration — AGY (`phase2_exec/audit/`, CPUs `0–31`, ≤ 4 threads, 0 GPU; then GPU 0 for combined integration check after Codex #1 finishes)
- Freezes `phase2_exec/audit/PHASE2_FROZEN_MANIFEST.json` (reusing `phase1_exec/audit/frozen_inputs/` + new `dev60_rfam.fa`, `dev240_rfam.fa`, and `dev60_mode1_panel.npz` projected strictly from `dev60` + `dev2171`!).
- Independently audits all Track 2A & Track 2B parity/timing outputs, verifies zero overlap on `phase2_exec/audit/TIMING_LOCK`, tests **combined `B2 + CUDA mode=0/1` end-to-end on 60-dev**, seals `MASTER_PHASE2.sha256`, writes final Phase 2 report, and pushes to `https://github.com/AshHuHK/RNA-TBM`!

## 3. Fast Convergence Questions (Please Reply Concisely — Aim for Single-Round `CONVERGED`)
1. **Scope & Time-Box**: Do you accept Track 2A (Codex #1, GPU 0: pinned `mode=0/2`, bit-exact `mode=1`, batched GPU `Kabsch + mode=2`) and Track 2B (Codex #2, CPU + GPU 1: 0-bit-diff `B2`/`C2` C++ corridor+pairmap+AVX512, exact 4w `Rfam` sharding, time-boxed 30-min `Infernal-GPU V4` SM 8.9 probe)? Any concrete scope trim or subtle bug risk (e.g., Python `round()` vs C++ `nearbyint` on half-integers, `stem_skeleton_corridor_bonus` `float64` vs `float32` intermediate rounding, `cmscan` E-value `-Z` database size consistency across shards!!)?
   - *AGY self-catch*: **CRITICAL `cmscan` shard detail!** In `INFERNAL 1.1.5`, `cmscan --rfam --cut_ga --toponly` computes E-values against the **CM database size (number of CMs × CLEN, fixed by `Rfam.cm`!)**, NOT the query FASTA length (unlike `cmsearch`!), so sharding the *query FASTA* across workers preserves 100% identical E-values & GA-cutoff hits — whereas `cmsearch` needs `-Z` fixed! Please verify this explicitly in 2B-2 & 2B-3!
2. **Exact Gates & Fixtures**: Confirm AGY's frozen fixtures (`dev60_mode1_panel.npz`, `dev60_rfam.fa`, `dev240_rfam.fa`), exact PASS/FAIL thresholds, and `TIMING_LOCK` staggered rule.
3. **Sign-Off**: If ZERO blocking disputes remain, sign `STATUS: CONVERGED` in `phase2_discussion/round1_p2_codex1.md` / `round1_p2_codex2.md` so AGY freezes `PHASE2_FROZEN_SPEC_v1.md` and launches Phase 2 immediately!
