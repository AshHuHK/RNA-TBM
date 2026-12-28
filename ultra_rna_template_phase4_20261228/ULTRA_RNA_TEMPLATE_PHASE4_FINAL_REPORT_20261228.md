# Ultra-RNA-Template Phase 4 Final Report (`ultra-rtbm 0.4.0`)

**Date**: 2026-12-28  
**Governance**: 3-Party Anti-Anchoring Converged (`AGY × Codex #1 × Codex #2`, 4/4 `CONVERGENCE_SIGN_OFF.sha256` PASS)  
**Audit Verdict**: **`OVERALL PASS`** (`AGY_INDEPENDENT_AUDIT_P4.json` — `22,721 / 22,721` SHA-256 PASS across 7 manifests, `52 / 52` `TIMING_LOCK` windows with `0` UTC overlap, `31 / 31` external offline unit tests PASS, full CPU/GPU CLI parity PASS)

---

## 1. Executive Summary & Three Engineering Decisions

Phase 4 attacked the exact three remaining runtime bottlenecks uncovered by Phase 3's mutually-exclusive profiling (`B2` `affine` `64.0%`, `pack` `medoid`/Python overhead, and `Rfam` `dev240` `s2800` `8.98 s` post-SSV straggler) under strict **0-bit-diff exactness** and **disjoint hardware/timing locks**:

| Track & Deliverable | Hard Acceptance Gate | Verified Measurement | Release Verdict (`ultra-rtbm 0.4.0`) |
|---|---|---|---|
| **Track 4A: GPU-Resident UID-Level Exact `classify` (`cuda-exact`, RTX 4090 GPU 0)** | 0 bit diff across all 193,942 matrices & 60-dev outputs; paired 4w warm `≥1.25×` (≥4/5 wins), no cold/P95 regression | • **0 bit diff** across all **193,942 matrices** (`1,689,777,235` FP32 cells, `16,457,799` traceback positions) + 37 arrays (`9,754,681` elems) + 180 files vs Phase 1 `A`<br>• GPU kernel: `520.77 MB` UID `sp` H2D **`22.76 ms`**, 3-wave compute **`126.21 ms`**, `11.87 MB` D2H **`1.82 ms`**<br>• Max compliant 3-producer GPU (strictly `≤6` total threads incl. 3 CUDA helper threads) vs dynamic 4w CPU: **warm `4.420 s` vs `5.352 s` = `1.1763×` (5/5 wins)**; **cold `7.977 s` vs `8.397 s` = `1.1119×` (3/3 wins)**; **hot-key P95 `1,087.07 ms → 457.38 ms` (`-57.93%`)**<br>• 1-producer GPU vs 4w CPU: warm `0.4647×` (`10.966 s`), cold `0.5678×` (`14.224 s`), P95 `489.90 ms` | **`EXPLICIT_EXPERIMENTAL_ONLY`** — Auto default stays `cpu-exact` (3-producer `1.1763×` < `1.25×` & cannot reach 4 CPU producers within the 6-thread cap). Explicitly callable via `--backend cuda-exact` (`full_evidence + exact` only). |
| **Track 4B-1: `Rfam` Bidirectional Dynamic Micro-Batch Queue (`rfam_dynamic_adapter.py`)** | Byte-identical `canonical.json` / `hit17.tsv` / projections; `dev240` 4w `≥1.20×` (≥2/3 wins); `dev60` 4w regression `≤5%` | • Process launch calibration (`64` shortest keys): **`94.84 ms`/extra process** (`1.541 s` amortized across 4 slots for 65 extra launches, fully absorbed in measured wall time)<br>• Paired 3× AB/BA/AB installed CLI (4w): **`dev240` `17.177 → 13.896 s` = `1.2291×` (3/3 wins)** (`1.2362×` ratio of medians); **`dev60` `12.680 → 11.946 s` = `1.0612×` (3/3 wins, 6.1% faster!)**<br>• 1w stays `static` (dynamic `41.97 → 53.70 s` on `dev240`, `22.54 → 26.30 s` on `dev60`)<br>• All 16 runs × 4 outputs byte-identical to Phase 2 (172 / 35 empty keys preserved); 364/364 dynamic logs cleanly terminated; cancel-on-failure negative tests PASS | **`DEFAULT PASS (4w dynamic / 1w static)`** — Enabled by default in `ultra-tbm rfam --workers 4`; explicit `--schedule static\|dynamic` override supported. |
| **Track 4B-2: `B2 pack` 5-Factor 0-Bit-Diff Optimization (`pack_opt_adapter.py`)** | 0 bit diff across all 32 (`2^5`) factorial masks & 30 batches; net `pack` `≥1.10×` (`≥10%` drop); end-to-end 1w/4w warm & P95 regression `≤+3%`; independent CPU `m3` replay & exact NumPy FP64 SVD preserved | • All 32 (`2^5`) factorial combinations (`5,760` files) + 30 end-to-end batches (`5,160` files) **0 bit diff** vs Phase 1 `A`/`S`<br>• Independent `pack` net time: **`3.252 s → 2.397 s` = `1.3571×` (`-26.31%`)** (`uid -481.1 ms`, `nominate -251.5 ms`, `medoid -116.6 ms`, `features -17.6 ms`, `fill -11.5 ms`)<br>• Paired end-to-end (5× AB/BA/AB/BA/AB): **1w warm `-4.92%` (`24.424 → 23.223 s`), P95 `-6.87%` (`1,259.6 → 1,173.2 ms`)**; **4w warm `-1.70%` (`5.201 → 5.113 s`), P95 `+1.38%` (`1,001.5 → 1,015.3 ms`)**<br>• Independent CPU `m3` replay assertion (`1,218` replays / `3,654` aligns per batch) & NumPy FP64 SVD strictly intact; corruption test triggers assertion | **`DEFAULT PASS (all 5 factors on)`** — Enabled by default on `full_evidence + cpu-exact`; explicit `--pack off\|all\|...` override supported. |

---

## 2. Track 4A Deep Dive: Bit-Exact GPU-Resident `classify` (`Codex #1`, GPU 0)

### 2.1 Architecture & Why PCIe Shrunk `12.98×`
Phase 3 profiling revealed that naive per-chain GPU offloading of 3-wave `mode=1` DP would transfer `6.759 GB` of FP32 score matrices across PCIe. Track 4A solved this structurally without altering a single rounding bit:
1. **Device-Resident Pool Assets (`585.18 MB` total)**: Load the 7,695 authorized template rows once onto RTX 4090 GPU 0 (`geom` `580,821,616 B` + stems, masks, relative offsets).
2. **UID-Level `sp` Upload (`520.77 MB` = `12.98×` PCIe reduction)**: The 70,773 candidate chains across 60 dev queries share only **19,728 unique `(query, UID)` pairs**, uploading `sp` (`520,771,024 B`) + descriptors (`27,504,672 B`) once per UID in **`22.76 ms`** H2D.
3. **3-Wave Device-Resident `--fmad=false` Execution (`126.21 ms` GPU compute)**: Extracted the audited Phase 2 `mode=1` warp recurrence/traceback kernel and executed `corridor → R0 (70,773) → ordered scatter → R1 (69,152) → fixed-point check → scatter → R2 (54,017)` completely inside GPU VRAM (`3.55 GiB` allocated; peak slot usage `501.2 MiB`), returning only the final `int16` `pair_map` (`11.87 MB` D2H in **`1.82 ms`**).
4. **CPU Hot-`cos` Finish (`84.6 ms`)**: Preserved exact CPU `n_usable` (`raw cos > -1.0f`) counts/tiers and independent `pack` replay verification.

### 2.2 Wave-by-Wave Bit-Exact Proof & Paired Benchmarks

| Wave | Active Matrices | FP32 DP Cells | Traceback Positions | Bit Diffs vs Phase 1 CPU `A` |
|---|---:|---:|---:|---:|
| `R0` | 70,773 | 603,032,992 | 5,935,951 | **0** |
| `R1` | 69,152 | 584,487,916 | 5,750,838 | **0** |
| `R2` | 54,017 | 502,256,327 | 4,771,010 | **0** |
| **Total** | **193,942** | **1,689,777,235** | **16,457,799** | **0** |

- **Stop-tag distribution (exact match)**: no-edges `1,380`, `R0` no-valid-edge `241`, `R1` no-valid-edge `11`, fixed-point `15,124`, completed `R2` `54,017`.
- **Boundary & negative tests**: 20 width/tie/half-even/repeated-edge probes (`1..768`), forced 4-chunk split parity, 13 fail-loud rejections (`std_only+cuda-exact`, `approx`, `NaN`, invalid offset/row/edge/stem, undersized slot, closed engine), zero-CUDA/Torch import all **PASS**.

| GPU Producers (Threads) | Regime | Dynamic CPU 4w (s) | Explicit GPU `cuda-exact` (s) | Paired Median Speedup | GPU Wins | CPU Key P95 (ms) | GPU Key P95 (ms) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 (4 threads) | Cold (3×) | 8.1857 | 14.2236 | `0.5678×` | 0/3 | — | — |
| 1 (4 threads) | Warm (5×) | 5.2216 | 10.9662 | `0.4647×` | 0/5 | 1,049.95 | 489.90 (`-53.3%`) |
| **3 (6 threads)** | **Cold (3×)** | **8.3971** | **7.9767** | **`1.1119×`** | **3/3** | — | — |
| **3 (6 threads)** | **Warm (5×)** | **5.3516** | **4.4198** | **`1.1763×`** | **5/5** | **1,087.07** | **457.38 (`-57.93%`)** |

**Why `EXPLICIT_EXPERIMENTAL_ONLY` (Honest Bottleneck Analysis)**:  
GPU compute + transfer totals only **`150.8 ms`** per 60-query batch (`22.76 + 126.21 + 1.82 ms`), cutting single-query tail latency (**P95**) by **`-57.93%` (`1,087 → 457 ms`)**! However, CPU-side `pre_u` GEMM (`4.90 s` summed across producers) + `pack` (`~3.5 s`) dominates end-to-end throughput, and CUDA's 3 internal helper threads cap total CPU producers at 3 under the strict `≤6` process-thread limit (`1.1763× < 1.25×` auto-default threshold). Hence `auto` stays strictly `cpu-exact`, while single-query / low-tail-latency GPU users can opt in via `--backend cuda-exact`.

---

## 3. Track 4B Deep Dive: `Rfam` Dynamic Queue & `B2 pack` 5-Factor Optimization (`Codex #2`, CPU)

### 3.1 Track 4B-1: `Rfam` Bidirectional Dynamic Micro-Batch Queue
- **Schedule rule (`rfam_dynamic_adapter.py`)**: Pure length + input-index deterministic ordering (zero sequence-content heuristics):
  1. Top 4 longest queries (`≥100 nt`) dispatched first to fill all 4 slots immediately;
  2. Remaining `≥100 nt` queries dispatched in **reverse order** as single-query micro-batches (so medium-length stragglers like `s2800` at 125 nt start early instead of sitting behind 30 longer queries!);
  3. `<100 nt` queries grouped into 8-query micro-batches (`dev240`: `44 + 25 = 69` batches; `dev60`: `16 + 6 = 22` batches).
- **Overhead calibration (`rfam_overhead_calib.json`)**: On the 64 shortest `dev240` queries across 4 cyclic balanced orders (`batch=1, 4, 8, 16`), median marginal launch overhead = **`94.84 ms`/extra process** (`1.541 s` amortized across 4 slots for 65 extra launches).
- **Paired 3× AB/BA/AB installed CLI results (4 workers)**:

| Panel | Static 4w (s) | Dynamic 4w (s) | Per-Pair Speedups | Paired Median | Wins | 1w Static / Dynamic (s) | Empty Keys Preserved |
|---|---:|---:|---|---:|---:|---:|---:|
| **`dev240`** | `17.177 / 16.786 / 17.479` | `13.806 / 13.896 / 14.221` | `1.244 / 1.208 / 1.229` | **`1.2291×`** | **3/3** | `41.973 / 53.698` | 172 / 172 |
| **`dev60`** | `12.645 / 12.680 / 12.869` | `11.946 / 11.949 / 11.834` | `1.059 / 1.061 / 1.087` | **`1.0612×`** | **3/3** | `22.539 / 26.297` | 35 / 35 |

- **Exactness & safety**: All 16 CLI runs × 4 outputs (`canonical.json`, `hit17.tsv`, `projection.json`, `dev2171_projection.json`) are byte-identical to Phase 2; all 364 dynamic worker logs pass clean completion markers; negative tests confirm non-zero exit, truncated log, and query-ID mismatch immediately cancel sibling slots and refuse manifest publication.

### 3.2 Track 4B-2: `B2 pack` 5-Factor 0-Bit-Diff Optimization
- **32-mask (`2^5`) full factorial ablation (`5,760` output files, `0` bit diff vs Phase 1 `A`)**:
  - Baseline `pack` net time: **`3.2523 s`** → All-5 enabled: **`2.3966 s`** = **`1.3571×` (`-26.31%`)**, mutually-exclusive coverage `99.34% / 99.11%`.
  - Marginal average savings across 16 matched pairs: `uid` reuse **`-481.05 ms`**, `nominate` shared sort/tier **`-251.46 ms`**, `medoid` index/buf reuse (exact NumPy FP64 SVD + block=96 preserved!) **`-116.62 ms`**, `features` **`-17.56 ms`**, `fill` **`-11.51 ms`**.
- **Paired end-to-end CPU guardrails (`5×` AB/BA/AB/BA/AB, 30 batches / 5,160 files 0 diff)**:
  - **1w**: Cold `26.694 → 25.197 s` (`-5.61%`), Warm **`24.424 → 23.223 s` (`-4.92%`)**, Key P95 **`1,259.64 → 1,173.15 ms` (`-6.87%`)** — PASS.
  - **4w**: Cold `8.118 → 8.358 s` (`+2.96%`), Warm **`5.201 → 5.113 s` (`-1.70%`)**, Key P95 **`1,001.51 → 1,015.35 ms` (`+1.38%`, within `+3%` gate)** — PASS.

---

## 4. Integrated `ultra-rtbm 0.4.0` Verification (`AGY_INDEPENDENT_AUDIT_P4.json`)

AGY merged Track 4B's production `pkg/` and Track 4A's `gpu_classify_adapter.py` + `lib4.sha256` into `phase4_exec/integrated_ultra_rtbm_v04/` (`ultra-rtbm 0.4.0`) and verified from a clean temporary external directory (`pip install --no-index --no-build-isolation --no-deps`):
1. **SHA-256 Integrity**: **`22,721 / 22,721`** PASS (`phase1` 8, `phase2` 4, `phase3` 28, `phase4_convergence` 4, `phase4_frozen` 25, `track4a` 10,239, `track4b` 12,413).
2. **Disjoint Hardware Locks**: `15` (Track 4A) + `37` (Track 4B) = **`52 / 52`** windows, **`0`** UTC overlaps.
3. **Zero-CUDA/Torch CPU-Only Import**: Importing `ultra_rtbm`, `geom3d_engine.adapter()`, AND `ultra_rtbm.gpu_classify_adapter` under `CUDA_VISIBLE_DEVICES=""` loads zero CUDA/Torch modules or `.so` libraries.
4. **Full Unit Test Suite**: **`Ran 31 tests in 8.781s — OK`** (`0` skipped; covers contracts, cache damage, single-writer locks, Rfam dynamic scheduling + cancellation, and 5-factor `pack` + corrupted-map replay rejection).
5. **End-to-End Installed CLI Parity**:
   - `ultra-tbm search --contract full_evidence --workers 4` (defaults: `cpu-exact`, `accepted_default` mmap, `pack_options=['uid','nominate','medoid','features','fill']`): **`6/6`** files byte-equal vs Phase 1 `A`.
   - `ultra-tbm search --contract std_only --workers 4`: **`2/2`** files byte-equal vs Phase 1 `S`.
   - `ultra-tbm rfam --workers 4 --panel dev60` (default `schedule="dynamic"`): exact Phase 2 SHA-256 hashes.
   - `ultra-tbm search --contract full_evidence --backend cuda-exact --workers 4` (GPU 0, zero extra env vars): **`6/6`** files byte-equal vs Phase 1 `A`.
   - Negative fail-loud checks (`std_only + cuda-exact` and `cuda-exact` without GPU): both rejected with non-zero exit and zero manifest publication.
   - `ultra-tbm search3d --backend auto` (GPU 0): **`5/5`** arrays byte-equal vs Phase 2 `geom_gpu.npz`.

---

## 5. Provenance & File Index

- **Frozen Spec & Convergence**: `phase4_discussion/PHASE4_FROZEN_SPEC_v1.md`, `phase4_discussion/CONVERGENCE_SIGN_OFF.sha256`
- **Frozen Inputs Manifest**: `phase4_exec/audit/PHASE4_FROZEN_MANIFEST.json` (`4e338c9526fa1f787a5691652c994d8000a32639f2f907785bd2ddeed94579b1`), `phase4_exec/audit/PHASE4_FROZEN_INPUTS.sha256`
- **Track 4A Report & Proofs**: `phase4_exec/track4a_gpu_classify/{TRACK4A_SUMMARY.md, parity_track4a.json, gpu_classify_adapter.py, lib4.sha256, pairs.tsv, batches.tsv, per_key.tsv, locks_track4a.jsonl, SHA256SUMS}`
- **Track 4B Report & Proofs**: `phase4_exec/track4b_rfam_and_pack/{TRACK4B_SUMMARY.md, parity_track4b.json, rfam_overhead_calib.json, rfam_metrics.json, pack_metrics.json, rfam_dynamic_adapter.py, pack_opt_adapter.py, locks_track4b.jsonl, SHA256SUMS}`
- **AGY Audit & Master Seal**: `phase4_exec/audit/{agy_independent_audit_p4.py, AGY_INDEPENDENT_AUDIT_P4.json, MASTER_PHASE4.sha256}`
- **Unified Package (`v0.4.0`)**: `phase4_exec/integrated_ultra_rtbm_v04/` (promoted to root of `RNA-TBM` GitHub repo)
