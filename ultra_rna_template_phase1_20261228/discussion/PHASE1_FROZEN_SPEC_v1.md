# Ultra-RNA-Template Phase 1 — Three-Way Converged Frozen Specification (`v1.0`)

- **Status**: **THREE-WAY CONVERGED & USER-APPROVED FOR IMMEDIATE EXECUTION** (`AGY` + `Codex #1 §217` + `Codex #2 §211`, zero blocking disputes)
- **Date**: 2026-12-28
- **Workspace Root**: `/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_ultra_rna_template_20261228/phase1_exec/`
- **Frozen Read-Only Bundle**: `phase1_exec/audit/` (`PHASE1_FROZEN_MANIFEST.json`, `FROZEN_INPUTS.sha256`, `affine_ref.so`, `frozen_inputs/*`, `TIMING_LOCK`)

## 1. Strict Input Whitelist & Zero-Leakage Boundary
- **Upstream Directories**: Strictly **READ-ONLY**. Never write to `work_rna_tpl_m2_20261225/`, `work_tbm_upperbound_20261225/`, `work_protenix_v1_0630_20261226/`, `RFM_github_repo/`, or `group_sync_20261218/`.
- **Forbidden Files**: NEVER open `meta/queries.json`, `meta/sequences.json`, or any `2025H2`/`2026`/`sealed`/`lockbox`/`.parquet` file.
- **Projected Zero-Leakage Inputs** (verified against `LOCKED.json` in `audit/FROZEN_INPUTS.sha256`):
  - `frozen_inputs/dev60_manifest.json`: 60 isolated `dev_queries` (`dev=True`, `alpha=0.9`, `7,695` `split.json` pool rows; exact `70,773` query×chain pairs, `19,728` query×UID pairs, `130,192,756` `mode=0` cells, `603,032,992` single-pass chain cells; buckets `≤32: 4,099`, `33–128: 13,704`, `129–256: 1,669`, `>256: 256`).
  - `frozen_inputs/dev2171_uid_map.json`, `dev2171_ri.npy`, `dev2171_ri_pool.npz`, `dev2171_rfam_pp.json` (`648` validated hits): projected strictly to the `2,171` authorized pre-2021 UIDs (`60` dev + `2,111` pool; `0` overlap with `GLOBAL_RNA_DENY` or any target/sealed set).
  - `frozen_inputs/mode2_panel_12x8199.npz`: exact 12 stratified query rows `[2, 4, 11, 66, 33, 886, 228, 9035, 1151, 237, 195, 7519]` × `8,199` ≥3-point valid templates = **`98,388` pairs / `959,594,440` cells**, host-centered in FP64 → contiguous FP32, with `scale = 1/d0(L_compact)^2`.
  - Allowed direct read-only upstream files: `pool/registry.json`, `pool/observed.npy`, `meta/input_pool.json`, `meta/deny.json`, `reranker_refit/dev_queries.json`, `reranker_refit/split.json`, `reranker_refit/pairridge.json`, `reranker_refit/LOCKED.json`, `prior/mono/<dev60_sha>.npz` (60 verified files only), and read-only source reference `affine.cpp`, `engine.py`, `compact.py`, `classify.py`, `pack.py`, `tbm_geometry_ext.py`, `tbm_metrics.py`.

## 2. Track Ownership, Resource Charter & Staggered Formal Timing
- **Staggered Formal Timing Protocol**: Development & parity testing run in parallel. **Formal wall-clock benchmarks MUST acquire `flock` on `phase1_exec/audit/TIMING_LOCK`** (with a note of start/end timestamp) so Track 1 and Track 2 NEVER compete on memory bandwidth or shared SSD during timed runs!
- **Track 1 — Codex #2 (`phase1_exec/track1_cpu_exact/`, CPUs `48–63,112–127`, ≤ 4 compute workers / ≤ 6 threads, `OMP/OPENBLAS/MKL=1`, ≤ 64 GiB RAM, GPU 1 idle)**:
  1. **Operator Panel (`Op-A` & `Op-B`)** on all `8,205` valid templates (`registry.json` + `observed.npy`, NOT expanding the 60-dev pool):
     - `Op-A`: all `539,110` finite `C1'` source rows (`72,486,449` elements) at `1×, 2×, 8×` reuse.
     - `Op-B`: sparse `bp_cww` ends (`5,772` non-empty chains, `266,690` source indices, `36,761,694` elements + zero-edge empty branch) at `1×, 2×, 8×` reuse.
     - Report `uint64` bitwise diff (`0` required), hot speedup, 8× incl. table build speedup, cold 1×/2× overhead, and exact break-even `N = ceil(t_build / (t_orig - t_cached))`.
  2. **Full-Query 60-Dev Replay (`A`, `B`, `C`)** using `audit/affine_ref.so`, `frozen_inputs/dev60_manifest.json`, `dev2171_*`, `LOCKED.json` (`alpha=0.9, ri=1.5, pp=5.0, pool=0.65, family=0.2, stem=1.5, pair=2.4`), `pairridge.json`, and pure array helpers from `compact.py` (no global upstream imports that touch `meta/queries.json`!):
     - **`A` (`ref_replay.py`)**: Exact isolated full-evidence `classify + pack` baseline on the 60 dev queries.
     - **`B` (`pair_exact.py`)**: Exact full-evidence acceleration: FP64 template-row geometry bonus table (`≤ 1 GiB` cap, on-demand/precomputed with build cost explicitly reported), query directed-edge `(a,b,w)` reuse + UID `unit(H[u])` cache, and `pairmap()` round-2 fixed-point exact early exit (skip round 2 iff round 1 yields identical valid mask & ordered `v` on directed edges `b`).
     - **`C` (`std_only.py`)**: Separate standard-tier-only lazy Top-Down interface (stops at 20 valid `std_le95` nominations in exact `retrieval` descending order; explicitly compared against exhaustive standard-tier-only reference, NEVER claiming full-evidence ledger equivalence).
  3. **Timing & Parity Deliverables**: Cold starts (`3×` fresh processes, OS cache state disclosed), warm `≥ 5×` interleaved AB/BA paired repetitions at **both `1` worker and `4` workers** (reporting total wall median, per-query P50/P95, length buckets `≤32, 33–128, 129–256, >256`, zero-edge & short-tier cases, fixed-point skip rate, peak RSS, raw JSONL/TSV logs, `parity.json`, and `SHA256SUMS`).
- **Track 2 — Codex #1 (`phase1_exec/track2_cuda_affine/`, GPU 0 `≤ 16 GiB` VRAM, CPUs `32–47,96–111`, ≤ 4 compute workers / ≤ 6 threads, ≤ 64 GiB RAM)**:
  1. **Standalone `sm_89` CUDA `ultra_affine`** compiled with `/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/evo2/bin/nvcc -O3 -arch=sm_89 --fmad=false --prec-div=true --prec-sqrt=true` (zero PyTorch C++ ABI dependency; exact `-1e12f`, `op=8.0f`, `ext=0.4f`, `N` mismatch, tie-break `diag > v > horiz`, `vi >= vo`, `hi >= ho`):
     - **`T2-Mode0` (Sequence Affine NW)**: Evaluated on exact `dev60_manifest.json` **`19,728` query×UID pairs (`130,192,756` cells)** + batch sizes `1, 8, 60` + synthetic `L=512` boundary + adversarial tie/gap/`N` fixtures — testing **BOTH score-only (`map=None`) AND score+traceback (`map!=None`)**.
     - **`T2-Mode2` (3D TM-Kernel DP)**: Evaluated on exact `frozen_inputs/mode2_panel_12x8199.npz` **`98,388` pairs (`959,594,440` cells)** — testing **BOTH score-only AND score+traceback** (including self-pairs & sparse-point `L=5` cases).
     - *Optional (only if mandatory items pass early)*: AVX-512 16-lane CPU `mode=0` reference comparison!
  2. **Timing & Parity Deliverables**: Compare full wall-clock (host packing + alloc + H2D + kernel + `cudaDeviceSynchronize()` + D2H + unpack) against `audit/affine_ref.so` at **`1` worker AND `4` workers** (cold + `≥ 5×` warm interleaved AB/BA reps), PLUS separate CUDA event kernel-only breakdown, per-length-bucket honesty (explicitly calling out short-chain/small-batch regimes where CPU wins!), peak GPU VRAM, peak RSS, `uint32` score & `int32` path diff audit (`0` required), raw JSONL/TSV logs, and `SHA256SUMS`.
- **Independent Audit & Coordination — AGY (`phase1_exec/audit/`, CPUs `0–31`, ≤ 4 threads, 0 GPU)**:
  - Builds independent verifier `independent_verify.py` checking BOTH Track 1 and Track 2 outputs against scalar `affine_ref.so` and raw inputs, audits all parity & staggered timing claims, checks optional combined `B + T2-Mode0` end-to-end 60-dev timing if both pass, seals master `SHA256SUMS`, and writes the final Phase 1 Technical Report.

## 3. Hard PASS/FAIL Gates (Each Branch Evaluated Independently)
| Branch | Bitwise / Discrete Parity Gate | Speed Gate |
|---|---|---|
| `Track 1 Op-A/Op-B` | `0` `uint64` diff across all `72.49M` & `36.76M` outputs + zero-edge/NaN/18Å/dup-index tests | Hot `Op-A` & `Op-B` **`≥ 2.0×`**; `Op-B` 8× incl. build **`≥ 1.25×`** (+ exact break-even `N`) |
| `Track 1 B vs A` (60-dev Full-Evidence) | `100%` bit-identical (`max |Δ| == 0`) across ALL fields, maps, tiers, decisions, 15 features, `medoid_tm`, scores, ordered top-8/4, compact arrays | Hot 60-query batch median **`≥ 1.30×`** (`≥ 4/5` AB/BA wins); cold & single-query hot P95 regression `≤ 10%` |
| `Track 1 C vs A` (60-dev `std_only`) | `100%` identical standard-tier nominations, features, scores, ordered top-8 | Same-output `std_only` hot **`≥ 2.0×`**; P95 no regression |
| `Track 2 T2-Mode0` (CUDA vs 4-worker scalar) | `0` `uint32` score diff & `0` `int32` path diff across all `19,728` pairs + adversarial + `L=512` fixtures | Full wall-clock (incl. H2D/D2H) vs 4-worker scalar **`≥ 1.5×`** on batch (explicitly disclosing small-batch/short-chain CPU-wins buckets) |
| `Track 2 T2-Mode2` (CUDA vs 4-worker scalar) | `0` `uint32` score diff & `0` `int32` path diff across all `98,388` pairs (`959.6M` cells) | Full wall-clock (incl. H2D/D2H) vs 4-worker scalar **`≥ 1.5×`** on batch (both score-only and score+path reported) |
