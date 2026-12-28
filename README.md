# RNA-TBM & Ultra-RNA-Template

High-accuracy **RNA Template-Based Modeling (RNA-TBM)**, strictly time-safe **Protenix RNA Template Bridge (`Stage M2`)**, and **bit-exact CPU + CUDA (`sm_89`) / AVX-512 acceleration (`Ultra-RNA-Template` / `ultra-rtbm 0.4.0`)** — companion repository to [`Ultra-RNA-MSA`](https://github.com/AshHuHK/Ultra-RNA-MSA/) and [`RFM`](https://github.com/AshHuHK/RFM).

---

## Project Progress & Key Verified Results (as of 2026-12-28)

| Milestone | Scope & Hardware | Headline Verified Result | Audit & Directory |
|---|---|---|---|
| **Part I: `Stage T` RNA-TBM Upper-Bound Breakthrough** (2026-12-25) | 4-layer 3D theoretical upper bound (`39 × 7,925`) + `Aligner-Omni` (`RiNALMo` + `Rfam Soft-PP` + `PairC2F` + `DualGeom` + `PairRidge15`) + `Protenix v0.5.0` hybrid & Route B (`val39`, `POST22_47`) | • 4-layer 3D upper bound: `22.51 → 14.53 → 9.79 → 7.58 → 4.91 Å`<br>• Pure TBM `val39`: Rank-1 **`14.00 Å`** (median `9.23 Å`, `-4.88 Å` vs NW) / Best@4 **`11.73 Å`**<br>• Strict 4-layer zero-exposure `<=2021-09-30` `POST22_47`: Rank-1 **`8.18 Å`** / Best@4 **`6.99 Å`** (`-3.26 Å` vs NW; novel single-chain `-6.70 Å`)<br>• Zero-param hybrid routing (`T3 ↔ Protenix v0.5.0`): `val39` **`13.65 Å`** (`-3.56 Å` vs native v0.5.0), `POST22_47` **`7.89 Å`** | `5,678 / 5,678` SHA-256 PASS · [`stage_t_rna_tbm_upperbound_20261225/`](stage_t_rna_tbm_upperbound_20261225/) |
| **Part II: `Stage M2` Time-Safe RNA Template Pack & `RNATemplateBridge`** (2026-12-25) | 964 keys / 1,237 RNA copies / 8,801 hits / 3,633 CIFs (`<=2021-09-30`, `Q-60d` cutoff) + Post-MSA `RNATemplateBridge` (`tri_wrapper` & `pair_conv`) on RTX 4090 | • 0 empty keys (`85.00%` median `C1'` cov), 4-layer anti-leakage + 0-PDB-overlap PairRidge15 refit<br>• Step-0 byte-identical parity (`A 10/10`, `B 7/7`, `C 4/4` PASS; `0.00000000` protein/cross-chain crosstalk) | `6,166 / 6,166` SHA-256 PASS · [`stage_m2_rna_template_package_20261225/`](stage_m2_rna_template_package_20261225/) |
| **Part III: `Ultra-RNA-Template` Phase 1 Dual-Track Bit-Exact Acceleration** (2026-12-28) | 3-party converged (`AGY × Codex #1 × Codex #2`), RTX 4090 `sm_89` CUDA (`--fmad=false`) + Xeon AVX-512 + 60 isolated dev-query exact CPU replay (`11` disjoint `TIMING_LOCK` windows) | • **Track 2 CUDA `mode=0` (19,728 pairs / 130M cells)**: **`0.911 ms`** (`267.46×` vs CPU4, `886×` vs CPU1) score-only; `14.24 ms` (`18.07×`) w/ path; **AVX-512 16-lane** `10.23 / 11.10 ms` (`24.18× / 18.94×`)<br>• **Track 2 CUDA `mode=2` 3D TM-kernel (12 × 8,199 = 98,388 pairs / 960M cells)**: **`6.394 ms`** (`~0.53 ms`/query!, **`137.23×`** vs CPU4, `496×` vs CPU1) score-only; `437.4 ms` (`2.70×`, pure kernel **`6.209 ms`**) w/ path<br>• **Track 1 CPU 60-dev Full-Evidence `A → B`**: **`1.458×` (1w) / `1.502×` (4w)** (P95 `-30.2%`, 22.0% fixed-point skips)<br>• **Track 1 Separate `std_only` `S → C`**: **`7.700×` (1w) / `5.916×` (4w)** (5.44% rows inspected)<br>• **Track 1 `Op-A/B` (109.2M elems)**: hot `25×–35×`; 4w shared-parallel build `Op-B 8×` **`2.082×`**<br>• **Parity**: **`0` `uint32` score diffs, `0` `int32` path diffs, `0` bitwise diffs across all 9.75M full-evidence & 109.25M operator elements!** | `1,041 / 1,041` SHA-256 PASS · [`ultra_rna_template_phase1_20261228/`](ultra_rna_template_phase1_20261228/) |
| **Part IV: `Ultra-RNA-Template` Phase 2 Dual-GPU Zero-Drift Acceleration** (2026-12-28) | 3-party converged (`AGY × Codex #1 × Codex #2`), RTX 4090 GPU 0 (`sm_89` reused pinned/page buffers, `mode=1`, `P=4×I=3` 3D Kabsch-DP) + CPU native C++ `B2/C2` + `Rfam` 4w exact sharding + GPU 1 `Infernal-GPU` probe (`11` disjoint `TIMING_LOCK` windows) | • **Track 2A CUDA v2 (borrowed-view reuse, 0 bit diff)**: `mode=0` w/ path **`2.165 ms (107.06×)`**, `mode=2` w/ path **`10.865 ms (101.40×)`** (`40×` faster than Phase 1's `437 ms`!), new bit-exact **`mode=1`** (6,928 real FP32 matrices / 73.3M cells, `cudaHostRegister` pinned input) **`16.196 ms (7.73×)`**<br>• **Track 2A Deterministic Full-Pool 3D Kabsch-DP (`12×8,199`, `P=4×I=3`, `1.18M` DP calls / `11.52B` cells)**: CPU4 `11,906 ms` → GPU 0 **`146.27 ms (81.87×, 12.19 ms/query)`** (`0 / 175.1M` path diffs, `max \|ΔTM\| = 0.0` vs CPU4, `≤ 4.11e-15` vs NumPy `kabsch_fit`)<br>• **Track 2B 60-dev Native C++ `B2 / C2` (0 bit diff across 30.3M checked elements)**: `B2` **`4.055×` (1w)**, `3.339×` (4w static, FAIL preserved honestly), **`4.224×` (4w dynamic dispatch, PASS: `21.99 s → 5.24 s`)**; `std_only` `C2` **`19.302×` (1w) / `14.479×` (4w, `1.43 s` = `23.8 ms/query`)**<br>• **Track 2B Exact 4w `Rfam` Sharding (4,178 CMs, `--cpu 0`)**: `dev240` **`2.817×` (PASS, 8/8 byte-identical)**; `dev60` `2.000×`<br>• **Track 2B GPU 1 `Infernal-GPU V4` Probe (114 CMs)**: **`NO-GO`** (`29 vs 53` hits due to `--notrunc -E 1` & `Z` semantic divergence, `43.3 s` vs `4.8 s` CPU `cmscan`) | `8,498 / 8,498` SHA-256 PASS · [`ultra_rna_template_phase2_20261228/`](ultra_rna_template_phase2_20261228/) |
| **Part V: `Ultra-RNA-Template` Phase 3 Unified `ultra_rtbm` (`ultra-tbm`) Package, Read-only `mmap` Cache & Diagnostics** (2026-12-28) | 3-party converged (`AGY × Codex #1 × Codex #2`), sibling package to [`ultra_rmsa`](https://github.com/AshHuHK/Ultra-RNA-MSA/tree/main/ultra_rmsa) (`pyproject.toml` + `ultra_rtbm/` + `tests/`), RTX 4090 GPU 0 + Xeon CPU (`45` disjoint `TIMING_LOCK` windows) | • **Installable `ultra_rtbm` / `ultra-tbm` CLI + `RTBMEngine` Python API**: contract-isolated (`full_evidence`, `std_only`, `rfam`, `search3d`, `build-cache`, `inspect`), CPU-only zero CUDA/Torch import, unique `run_id` + atomic `run_manifest.json`, **20/20** offline tests + **39/39** adversarial checks + **13,104** snapshot files 0 diff<br>• **Zero wrapper degradation**: `full_evidence` 1w `+0.06%` / 4w **`-0.96%`** (`5.024 → 4.976 s`); `std_only` 1w `+0.22%` / 4w `+2.85%`; `rfam` `dev240` `+6.90%`<br>• **Immutable Read-Only `mmap` Cache (`1.315 GB` core tables, 7,695 pool rows — default-enabled PASS)**: 4w cold batch **`1.253×` (`full_evidence`) / `1.524×` (`std_only`)**, 6-key single-query fresh cold medians **`57.1%–73.8%` / `56.3%–61.6%`**, warm overhead `≤1.47%`, breaks even in 7 cold batches, 4w PSS `-16.4%`<br>• **Bundled `search3d` (`12×8,199`, `P=4×I=3`, lease-guarded borrowed views)**: 6-rep AB/BA **`147.866 ms`** median / **`152.689 ms`** P95 (**`78.789×`** vs CPU4), `0 / 175.1M` path diffs, `max \|ΔTM\| = 2.92e-14` vs NumPy, zero-env GPU 0 auto-resolution verified<br>• **Empirical Bottleneck Dissection**: `B2` `classify` (`96.6%` covered) = `64.0%` `affine` (`193,942` matrices / `6.759 GB`) + **`26.6%` `pre_u` GEMM**; `pack` (`98.4%` covered) = **`41.7%` `medoid` SVD**; `Rfam` `cmscan --timeF1` proves F1 is only **`4.0%` (`0.588 s / 14.78 s`)** on `dev240` (`s2800` alone takes `8.98 s` post-SSV vs `0.01 s` `--timeF1`) | `15,735 / 15,735` SHA-256 PASS · [`ultra_rna_template_phase3_20261228/`](ultra_rna_template_phase3_20261228/) |
| **Part VI: `Ultra-RNA-Template` Phase 4 (`ultra-rtbm 0.4.0`): GPU-Resident Exact `classify`, `Rfam` Dynamic Micro-Batching & 5-Factor `B2 pack`** (2026-12-28) | 3-party converged (`AGY × Codex #1 × Codex #2`), RTX 4090 GPU 0 (`sm_89`, `--fmad=false`) + Xeon CPU (`52` disjoint `TIMING_LOCK` windows), promoted to `ultra-rtbm 0.4.0` | • **Track 4A GPU-Resident UID-Level `classify` (`--backend cuda-exact` — `EXPLICIT_EXPERIMENTAL_ONLY`)**: **0 bit diff** across all **`193,942` matrices** (`1,689,777,235` cells, `16,457,799` traceback positions) + 180 files vs Phase 1 `A`; UID `sp` upload cuts PCIe **`12.98×`** (`6.76 GB → 520.8 MB`: H2D **`22.76 ms`**, 3-wave GPU compute **`126.21 ms`**, D2H **`1.82 ms`**); max compliant 3-producer GPU vs dynamic 4w CPU: **warm `1.1763×` (`5.352 → 4.420 s`, 5/5 wins)**, **cold `1.1119×` (`8.397 → 7.977 s`, 3/3 wins)**, **hot-key P95 `-57.93%` (`1,087.1 → 457.4 ms`)**; CPU stays `auto` default because 6-thread cap limits to 3 producers (`1.1763× < 1.25×` gate)<br>• **Track 4B-1 `Rfam` Bidirectional Dynamic Micro-Batch Queue (`DEFAULT PASS` for 4w, 1w stays `static`)**: calibrated **`94.84 ms`/extra process** overhead (`64` shortest keys); paired 3× AB/BA/AB installed CLI (4w): **`dev240` `17.177 → 13.896 s` = `1.2291×` (3/3 wins)**, **`dev60` `12.680 → 11.946 s` = `1.0612×` (3/3 wins)**; all 16 runs × 4 outputs byte-identical to Phase 2 (172/35 empty keys preserved)<br>• **Track 4B-2 `B2 pack` 5-Factor Optimization (`DEFAULT PASS` all 5 factors)**: all 32 (`2^5`) factorial masks (`5,760` files) + 30 batches (`5,160` files) **0 bit diff**; independent `pack` net **`3.252 → 2.397 s` = `1.3571×` (`-26.31%`)**; end-to-end 1w **`-4.92%` warm / `-6.87%` P95**, 4w **`-1.70%` warm / `+1.38%` P95**; independent CPU `m3` replay & exact NumPy FP64 SVD strictly preserved<br>• **Integrated `ultra-rtbm 0.4.0`**: clean offline external install + zero-CUDA CPU import + **31/31** unit tests (0 skipped) + CPU & GPU CLI parity PASS | `22,721 / 22,721` SHA-256 PASS · [`ultra_rtbm/`](ultra_rtbm/), [`ultra_rna_template_phase4_20261228/`](ultra_rna_template_phase4_20261228/) |
| **Part VII: Head-to-Head External TBM Accuracy & Speed Benchmark (P0 + P1: 3 Panels, 86 Post-2021 RNAs, 61 Method Views)** (2026-12-28) | Strict blind-to-GT apples-to-apples benchmark across **3 zero-PDB-overlap panels**: `POST22_47 × 4,966` (`<=2021-09-30`), `val39 × 4,966 cut2021` (`0` exact seqs), `val39 × 7,925 prior` (`0` exact seqs), unified 3-bead (`≥3 C1'`) + native `C1'`, `140` disjoint `TIMING_LOCK` windows, `US-align -TMscore 1` audit | • **Zero-3D Pure TBM (`ours_seqonly`) beats EVERY external sequence/family TBM baseline across ALL 3 panels**:<br>  – `POST22_47`: **`TM 0.3097 / lDDT 0.6098 / 9.33 Å`** (`NOV17` **`0.525 / 10.54 Å`** vs `sol1/sol2/NW` `0.33 / 15.7–16.3 Å`, **`-5.2 to -5.8 Å`**); vs `Kaggle sol2` `+0.0333 TM (p_holm=0.0096), -2.99 Å`; vs `RNAPro sol1` `+0.0858 lDDT (p<1e-4), -2.50 Å`; **P1 offline-indexed Rfam slashes latency `2.35×` (`25.46 → 10.84 s` 4w; `28.82 → 10.33 s` 1w — `2×` faster than 1w `sol1`!; P95 `6.29 → 0.73 s`, `8.6×` cut) with `0` bit drift!**<br>  – `val39 cut2021` (`0` exact seqs): **`TM 0.2249 / lDDT 0.3921 / 19.49 Å` (`35.9% ≤10 Å` vs `20.5%`)**, **statistically significant on ALL 3 metrics (`all p ≤ 0.010`)** vs `RNAPro sol1` (`+0.039 TM, -3.92 Å`), `Kaggle sol2` (`+0.026 TM, -4.29 Å`), `NW` (`-3.37 Å`), `Rfam+NW` (`-3.83 Å`), `BLASTN` (`23/39` hits), `MMseqs2` (`14/39`), `nhmmer` (`5/39`)<br>  – `val39 prior` (`0` exact seqs): **`TM 0.2901 / lDDT 0.4473 / 17.46 Å`** beats `sol1/sol2/NW/Rfam+NW` (`lDDT all p ≤ 0.042`; native `sol1` `29.54 Å`)<br>• **Shared Independent-NW Top-20 Ablation (`POST22_47`, fixed 940 pairs)**: `NW` (`0.287 TM / 11.72 Å`) → `PairC2F` aligner (`0.294 / 11.31 Å, p=0.032`) → `+ PairRidge` Zero-3D rerank (**`0.316 TM / 0.613 lDDT / 9.37 Å`**, matching/beating `US-align` 3D reranking `0.315 / 0.570 / 9.35 Å` with zero 3D folding!)<br>• **Tier G (same `Protenix v0.5.0` queries)**: **`ours_t5b/t3_reranker_3d`** beats `US-align` across panels (`val39 prior`: **`TM 0.3444 / lDDT 0.5013 / 14.00 Å` / `51.3% ≤10 Å`** vs `US-align` `0.2712 / 17.44 Å` [`+0.073 TM p=0.006, -3.44 Å p=0.010`] AND beats `Protenix v0.5.0` direct `17.21 Å` [`-3.20 Å p=0.038`]); full-pool GPU **`ours_search3d_gpu`** (`0` dropped) runs **`62.9×` faster** than 4w C++ `US-align` on `POST22_47` (`0.61 vs 38.3 s`, `p=0.57` TM) and **`~1,984×` / `~2,090×` faster** on long-RNA `val39` (`1.71 / 2.68 s` full pool vs `3,389 / 5,595 s` extrapolated full `US-align`!) | `33,176 / 33,176` SHA-256 PASS · [`tbm_external_benchmark_20261228/`](tbm_external_benchmark_20261228/) |

---

## Unified CLI & Python API (`ultra-tbm` v0.4.0, sibling to `ultra-rmsa`)

```bash
# Install offline / editable (CPU-only install requires zero CUDA/Torch/riboseek!)
pip install --no-build-isolation --no-deps -e .

# 1. Inspect frozen assets, tool/library SHA-256 & optional cache verification
export ULTRA_RTBM_MANIFEST=/path/to/PHASE3_FROZEN_MANIFEST.json
ultra-tbm inspect

# 2. Build immutable read-only mmap cache (1.315 GB core tables; atomic publish + single-writer lock)
ultra-tbm build-cache --cache-dir ./mmap_dev
ultra-tbm inspect --cache-dir ./mmap_dev --verify-cache

# 3. Run strict 0-bit exact template search (explicit non-interchangeable contracts)
#    Default: cpu-exact + accepted read-only mmap + 5-factor bit-exact pack optimization
ultra-tbm search --contract full_evidence --mode exact --workers 4 --key 2LJJ_A
ultra-tbm search --contract std_only      --mode exact --workers 4

#    Optional ablation / explicit experimental GPU 0 classify backend (-57.9% hot-key P95, 0 bit diff):
ultra-tbm search --contract full_evidence --mode exact --workers 4 --pack off
ultra-tbm search --contract full_evidence --mode exact --backend cuda-exact --workers 4 --key 2LJJ_A

# 4. Run exact Rfam scan + family-level cmalign + projection
#    Default: dynamic micro-batch queue at 4 workers (1.229x dev240, 1.061x dev60), static at 1 worker
ultra-tbm rfam --mode exact --workers 4 --panel dev240
ultra-tbm rfam --mode exact --workers 4 --panel dev240 --schedule static

# 5. Run deterministic P=4xI=3 full-pool 3D Kabsch-DP search (GPU 0 auto or CPU4 ref)
ultra-tbm search3d --mode deterministic --backend auto --panel /path/to/mode2_panel_12x8199.npz

# 6. Run contract, cache-damage, lease, Rfam-dynamic, 5-factor pack & zero-CUDA tests (31/31 PASS)
python3 -m unittest discover -s tests -v
```

---

## Repository Layout

```text
RNA-TBM/
├── README.md
├── .gitignore
├── pyproject.toml                             # Installable `ultra-rtbm 0.4.0` package (`ultra-tbm` CLI)
├── ultra_rtbm/                                # Unified Python orchestrator (sibling to Ultra-RNA-MSA/ultra_rmsa)
│   ├── cli.py / api.py / assets.py            # Contract-isolated CLI, RTBMEngine, SHA-256 verified asset discovery
│   ├── cache.py / pool.py / search.py / native.py / standard.py / reference.py / rfam.py
│   ├── rfam_dynamic_adapter.py                # Phase 4B-1 bidirectional dynamic Rfam micro-batch queue (default 4w)
│   ├── pack_opt_adapter.py                    # Phase 4B-2 5-factor 0-bit-diff B2 pack optimizer (default all-on)
│   ├── gpu_classify_adapter.py / lib4.sha256  # Phase 4A explicit GPU-resident UID exact classify (--backend cuda-exact)
│   └── geom3d_engine.py / geom3d_adapter.py   # Phase 3A deterministic 3D Kabsch-DP adapter (CPU4 & CUDA, lease-guarded)
├── tests/                                     # 31 contract, cache-damage, lease, Rfam-dynamic, pack & zero-CUDA tests
├── ultra_rna_template_phase4_20261228/        # Phase 4 Final Report, 3-way Frozen Spec, Audit, Track 4A/4B evidence & SHA256SUMS
├── ultra_rna_template_phase3_20261228/        # Phase 3 Final Report, 3-way Frozen Spec, Audit, Track 3A/3B evidence & SHA256SUMS
├── ultra_rna_template_phase2_20261228/        # Phase 2 Dual-GPU Zero-Drift Acceleration (CUDA v2 + 3D Kabsch + Native B2/C2 + Rfam)
├── ultra_rna_template_phase1_20261228/        # Phase 1 Dual-Track Bit-Exact CPU + CUDA/AVX-512 Acceleration
├── stage_m2_rna_template_package_20261225/    # Strictly time-safe M2 RNA template pack + RNATemplateBridge
└── stage_t_rna_tbm_upperbound_20261225/       # 4-layer 3D upper bound, Aligner-Omni, Route B, POST22_47 eval
```

---

## Future Research Direction (Separately Scoped from Zero-Drift Engineering)

- **Zero-Leakage Biological 3D Reranking Study (`Protenix v0.5.0`)**: With `ultra-tbm search3d` (`12.2 ms/query` full-pool deterministic 3D Kabsch-DP) and `ultra-rtbm 0.4.0` now sealed and verified bit-exact, the natural next scientific milestone is a separately approved evaluation on strictly zero-leakage frozen `val39` / `POST22_47` testing whether full-pool 3D geometric retrieval using deployable predicted query coordinates improves downstream template selection and `Protenix v0.5.0` accuracy.

---

## Reproducibility Note

Large binary caches (`*.npy`, `*.npz`, `*.so`, `*.cif`, model checkpoints) are excluded via `.gitignore`. All exact input/output hashes, CUDA/C++ source & build scripts (`classify.cu`, `warp4.cuh`, `finish.cpp`, `build_gpu.sh`, `build_cpu.sh`, `REPRODUCE.md`), and step-by-step replay commands are preserved verbatim.
