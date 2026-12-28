# Round 1 Independent Technical Position — AGY (Sealed Before Codex Dispatch)

- **Author**: AGY
- **Timestamp**: 2026-12-28 (sealed prior to waking Codex #1 / Codex #2)

## 1. Bottleneck Anatomy Across Three Distinct Regimes

Inspecting `STEP1_BUILD_SUMMARY.md`, `engine.py`, `affine.cpp`, `classify.py`, `pack.py`, `rflibrary.sh`, `rftarget.sh`, `pp.py`, `mono.py`, `embed_m2.py`, and `build_rna_tpl_v2.py` reveals that our RNA template pipeline operates in **three very different compute regimes**:

| Regime | Dominant Bottlenecks (from real code & measurements) | Why MSA Logic Does Not Transfer Blindly |
|---|---|---|
| **Regime A: Offline Training-Pack Build** (`964–1,349` queries × `8,205` templates; `~879 s` excl.\ SHA audit) | 1. `Rfam cmscan + cmalign`: **`358.3 s` (`40.8%`)** — single-threaded `--cpu 1` in `rflibrary.sh`/`rftarget.sh`/`pp.py`!<br>2. Full alignment (`classify.py` 1.50M pairs + `engine.py` `nw`/`pairmap`): **`202.3 s` (`23.0%`)**<br>3. `parse_pool.py` CIF scan: **`157.5 s` (`17.9%`)** (one-time)<br>4. `mono.py` (`TS14k` bs=1 + `ViennaRNA` 1-thread): **`114.4 s` (`13.0%`)**<br>5. `embed_m2.py` (`RiNALMo` no-FlashAttn): **`34.8 s` (`4.0%`)** | Template DB is only `3,069` unique seqs (`181,623 nt`, `444 MB` FP16 `ri.npy`, `~25 MB` `observed.npy`), NOT 24.4 GB! I/O is tiny; compute is dominated by unparallelized Infernal + scalar C++/NumPy inner loops. |
| **Regime B: Online Single-Query Inference** (1 new RNA query, pool priors precomputed & resident in RAM/VRAM) | 1. Single-query `cmscan --rfam --cut_ga` over `4,227` CMs + `cmalign` (`~3–15 s` on 1 CPU)<br>2. `ViennaRNA` `O(L^3)` ensemble (`0.1–8 s` for `L=200–738`) + `TS14k` + `RiNALMo`<br>3. `prep()` 3,000 scalar `nw()` calls + `PairC2F` on Top-20 (`~0.5–3 s` depending on `L`)<br>4. Optional `A_DualGeom` 3D fold-space alignment + `medoid()` SVD (`~1–10 s` on CPU) | Single-query latency is killed by serial `cmscan`, serial `nw`, CPU `PairC2F`, and long-RNA `ViennaRNA` — NOT template disk reads. |
| **Regime C: Accuracy-Unlocking Full-Pool 3D Search (`A_DualGeom`) & 10×–100× Pool Scaling** | `Stage T` proved `A_DualGeom` (iterative 3D Kabsch-DP, `affine mode=2`) gives `-2.85` to `-4.22 Å` (`646W/104L`) and rescues rank-#441 twilight homologs, yet currently only runs on Top-20/40 shortlists because CPU `affine mode=2` + `medoid()` SVD is too slow across 8,205 chains (or future 100k fragment/pseudo-template pools). | Here GPU changes the **algorithmic frontier**, not just wall-clock time! |

## 2. High-ROI Transfers vs. Traps

### High-ROI Transfers
1. **From `Ultra-RNA-MSA` (`Infernal-GPU V4` + `rMSA opt7` parallelization)**:
   - Our `Rfam` step uses `INFERNAL 1.1.5` (`cmscan --rfam --cut_ga --toponly`, NOT `1.1.3` — critical version distinction!).
   - **`Infernal-GPU V4` (`infernal-gpu-opt/`) is explicitly built for `INFERNAL 1.1.5`** and already documents `infernal-gpu search/hybrid --cm-lib Rfam.cm`!
   - Even simpler & zero-build-risk baseline win: parallelizing `cmscan` across CPU cores/sharded queries or sharded `Rfam.cm` + parallel `pp.py` (`mp.Pool` over families) gives an immediate **exact, bit-identical** `10×–25×` speedup on our 128-core Xeon, and building `Infernal-GPU V4` for SM 8.9 tests GPU `cmsearch`/`hybrid` directly on `Rfam.cm`!
2. **From `MMseqs2-GPU` / `CUDASW++4.0` / `colabfold-cuda` (Resident GPU DB + Wavefront CUDA DP + Zero-Python Fusion)**:
   - Entire template pool fits effortlessly in `< 600 MB` VRAM (`ri.npy` 444 MB FP16 + padded sequences < 1 MB + `observed.npy` 3-bead coords ~25 MB + `bp_cww` CSR/bitmask ~10 MB).
   - **Kernel 1 (`Mode-0` Batched Affine NW)**: `affine.cpp` currently executes scalar `if (mode==0/1/2)` inside the innermost `(i,j)` loop! A **CUDA anti-diagonal/wavefront batched Affine NW** (1 warp or threadblock per template, or 16-lane AVX-512 multi-target SIMD on CPU as exact reference) processes 1 query × 3,000 templates in **`< 2–5 ms`** (vs. hundreds of ms–seconds scalar).
   - **Kernel 2 (`Mode-1` Fused `RiNALMo` Tensor-Core GEMM + `PairC2F` 2-Round Pair-DP)**: Replacing CPU NumPy `q['h'] @ unit(H[u]).T` + Python `pairmap()` (`d2`, `exp`, `np.add.at`) + 3× scalar `affine(mode=1)` calls with GPU batched FP16→FP32 GEMM + CUDA wavefront `PairC2F` eliminates Python/NumPy overhead and scales effortlessly to exhaustive 1.5M-pair audits OR `< 10 ms` online Top-40 refinement.
   - **Algorithmic Exactness Shortcut (Zero-Error)**: In `classify.py` / `build_rna_tpl_v2.py`, when full 1.5M-row audit ledger is NOT required (online inference & standard training cache build), lazy Top-Down evaluation in descending `z['retrieval']` order until `20 std_le95 + 20 high_id` valid candidates are found reduces `PairC2F` invocations by **`~37×`** with **100% mathematically identical** nominated sets and scores!
3. **From `GTalign` / `Foldseek-GPU` (GPU `Mode-2` Iterative Kabsch-DP + Batched `3×3` SVD `medoid_tm`)**:
   - Porting `affine mode=2` (Cartesian TM-kernel DP) + iterative closed-form `3×3` Kabsch (Horn quaternion / Jacobi SVD) + `engine.py::medoid()` directly to CUDA enables **full-pool `8,205`-chain 3D fold-space search (`A_DualGeom`) in tens of milliseconds**!
4. **From `colabfold-cuda` + `cuEquivariance` (`0.9.0` already installed!)**:
   - Accelerating `RNATemplateBridge` (`tri_wrapper`, currently `52.8 / 85.5 ms` on `3qjj`) via `cuequivariance_torch` Triangle Attention / Triangle Multiplicative Update + `torch.compile`, AND accelerating `mono.py`/`embed_m2.py` with PyTorch native SDPA + dynamic batching + `torch.compile`.

### Traps / False Economies to Avoid
1. **TRAP 1**: Replacing `PairC2F` / `DualGeom` with pure `Riboseek GPU` / `MMseqs2-GPU` 1D prefiltering. Both `Ultra-RNA-MSA` (twilight tRNA recall `3.9%–15.9%`) and `Stage T Track T1` (`L2` true 3D winner + 1D NW = `15.85 Å`) proved 1D recall is NOT the bottleneck; losing structure-aware alignment destroys accuracy.
2. **TRAP 2**: Trying to patch `INFERNAL 1.1.5` using `Ultra-RNA-MSA`'s `rmsa-opt/infernal-1.1.3-patches/` (version mismatch `1.1.3` vs `1.1.5`!). For Infernal 1.1.5 on GPU, use `infernal-gpu-opt/` (which targets 1.1.5!) or native multi-worker `cmscan` sharding + `Rfam` seed prefilter with exact fallback.
3. **TRAP 3**: Rewriting `parse_pool.py` in CUDA (it is I/O/text-bound mmCIF parsing done once offline; multi-core `gemmi` is already plenty).
4. **TRAP 4**: Ignoring **exact floating-point tie-breaks**! In `M2` (`engine.py` / `build_rna_tpl_v2.py`), `std_le95` vs `high_id` boundary (`20*n_match <= 19*n_aligned`) and `medoid_tm` SVD sign/precision (`NumPy 1.26.4` vs `2.x`) can flip borderline ties if DP traceback priority (`diag > v > horiz`) or float accumulation order drifts. Every GPU kernel MUST encode identical tie-break rules (`>=` vs `>`) and be audited on exact traceback & top-8 set overlap!

## 3. Recommended Phase 1 Scope (Executable Immediately on This 2×4090 Node)

Phase 1 should deliver an **end-to-end, benchmarked, parity-certified `Ultra-RNA-Template v1` acceleration engine** targeting the **three biggest real bottlenecks** (covering **>80% of runtime** AND unlocking full-pool 3D `A_DualGeom`), strictly read-only on frozen `M2`/`T3` inputs:

1. **Workstream A (GPU 0 — Codex #1): `Ultra-Align CUDA` (`affine mode 0/1/2` + `RiNALMo` GEMM + `PairC2F` + GPU `medoid_tm` & Full-Pool 3D `A_DualGeom` Kernel)**
   - Build a standalone C++/CUDA extension (`nvcc 12.9`, SM 8.9) + optional AVX-512 C++ baseline for `affine.cpp`:
     - **A1**: Batched GPU `Mode-0` Affine NW (resident padded template sequences, exact tie-break parity with `affine.cpp` `mode=0`) — benchmark on 964 M2 queries × 3,069 unique templates (100% score & path parity check!).
     - **A2**: Resident FP16 `ri.npy` (444 MB) Tensor-Core GEMM + GPU `Mode-1` `PairC2F` (2-round pair-bonus DP) + **exact lazy Top-Down `classify/pack`** — verify 100% Top-8/Top-4 rank parity on real M2 queries + measure speedup on both single-query online latency and 964-query batch build!
     - **A3**: GPU `Mode-2` Cartesian TM-kernel DP + batched `3×3` Kabsch/SVD (`medoid_tm` + **full-pool 8,205-chain 3D `A_DualGeom` prototype** benchmarked on `val39` Pass-1 Protenix v0.5 structures!) — measuring both wall-clock (`ms/query`) and whether full-pool 3D search beats shortlist-only `T3`!
2. **Workstream B (GPU 1 — Codex #2): `Ultra-Prior & Trunk` (`Rfam cmscan/cmalign` Acceleration + `TS14k`/`RiNALMo` Query Fast-Path + `cuEquivariance` `RNATemplateBridge`)**
   - **B1 (`Rfam` #1 bottleneck, `358.3 s`)**: Benchmark & implement:
     - Exact multi-worker query/CM-sharded `cmscan` + parallel `pp.py` (`cmalign`) on real M2 `target.fa` / `library.fa` (100% byte-identical `rfam_pp.json` parity!).
     - Test compiling & running `ref_ultra_rna_msa/infernal-gpu-opt` on RTX 4090 (SM 8.9, CUDA 12.9) against `Rfam.cm` (real `hits.tbl` parity & speedup vs CPU `cmscan`).
     - Test an adaptive **`MMseqs2` Rfam-seed prefilter + exact `cmscan` fallback** for single-query online latency (measure exact recall vs latency trade-off!).
   - **B2 (`Query 2D + LM` fast-path)**: Optimize `mono.py` (multi-process `ViennaRNA` + batched BF16/SDPA/`torch.compile` `TS14k`) and `embed_m2.py` (PyTorch SDPA Flash/MemEff backend + batched `RiNALMo`), measuring exact numerical drift (`max |Δ|`) and speedup.
   - **B3 (`RNATemplateBridge` neural acceleration)**: Benchmark `cuequivariance_torch` / `torch.compile` / BF16 on `Stage M2` `RNATemplateBridge` (`tri_wrapper` on `3qjj` 255 tok & `369 nt` & `512 nt`), verifying Step-0 parity & forward/backward speedup.
3. **Workstream C (AGY — Independent Coordinator, End-to-End Pipeline Integration & Adversarial Parity Auditor)**:
   - Independently audit every kernel & module delivered by Codex #1 and Codex #2 on a unified held-out test harness (exact M2 `m2_manifest.json` 964-query / stratified subset parity, single-query cold/warm latency breakdown, `Stage T` `val39` accuracy verification for full-pool GPU `A_DualGeom`), verify `SHA256SUMS`, and author the final Phase 1 Technical Report.

## 4. Concrete Phase 1 PASS/FAIL Gates
- **Gate 1 (Exact Parity)**:
  - `Mode-0` GPU NW vs `affine.cpp`: **100.0% exact score match** (within `1e-5` float tolerance, `0` rank inversions on top-20) and exact traceback parity (disclosing any deterministic equal-score tie differences).
  - `Rfam` parallel / `Infernal-GPU`: **100.0% hit-set & `PP` agreement** with M2 `prior/rfam_pp.json` on tested queries.
  - Lazy Top-Down `classify+pack` vs exhaustive `pack.py`: **100.0% identical Top-8 `std_le95` & Top-4 `high_id` hits and ranks** across audited M2 queries.
- **Gate 2 (Real Wall-Clock Speedup on This Node)**:
  - `Mode-0` full-pool NW: **`≥ 20×`** vs scalar `affine.so` (single-query latency **`< 10 ms`** across 3,069 unique templates).
  - `PairC2F` + `RiNALMo` GEMM (batch or online): **`≥ 10×`** end-to-end vs CPU `engine.py`/`classify.py`.
  - `Rfam cmscan + cmalign`: **`≥ 10×`** batch speedup (exact) and **`< 1 s`** online single-query target (with exact fallback).
  - Full-pool 3D `A_DualGeom` (8,205 templates): **`< 100 ms/query`** on single RTX 4090 (demonstrating previously impossible full-pool 3D search!).
- **Gate 3 (Zero-Regression / Zero-Leakage)**: Zero edits to any frozen upstream folder; zero access to `2025H2`/`2026`/`sealed`/`lockbox`/`.parquet`; full `SHA256SUMS` pass.

## 5. Top 3 Engineering Risks
1. **CUDA 12.9 (`evo2/bin/nvcc`) vs `protenix` PyTorch 2.7.1 (`cu126`) ABI**: Compiling custom CUDA into a standalone `.so` (`extern "C"` via `ctypes`, just like `affine.so`!) avoids PyTorch C++ extension ABI mismatches cleanly; or use Triton 3.3.1 for PyTorch-integrated kernels (`PairC2F`/`medoid`).
2. **`cmscan` (query-vs-CM-DB) vs `Infernal-GPU` `cmsearch` (CM-vs-seq-DB) directionality**: `Infernal-GPU` is optimized for many-seqs vs CM-lib (`cmsearch --nohmm` / `hybrid`); for 1 single query vs 4,227 CMs, GPU launch/CM-load overhead may dominate unless CMs stay GPU-resident in a persistent daemon or are prefiltered first! Must benchmark both cold and warm!
3. **DP tie-breaking & `medoid_tm` float64 SVD sensitivity**: `engine.py::medoid()` uses `float64` SVD and showed minor tie sensitivity between NumPy 1.26.4 and 2.4.3. Keeping `medoid()`'s final `3×3` SVD in `float64` on GPU (or verifying exact rank agreement) prevents spurious rank flips.
