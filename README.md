# RNA-TBM & Ultra-RNA-Template

High-accuracy **RNA Template-Based Modeling (RNA-TBM)**, strictly time-safe **Protenix RNA Template Bridge (`Stage M2`)**, and **bit-exact CPU + CUDA (`sm_89`) / AVX-512 acceleration (`Ultra-RNA-Template`)** — companion repository to [`Ultra-RNA-MSA`](https://github.com/AshHuHK/Ultra-RNA-MSA/) and [`RFM`](https://github.com/AshHuHK/RFM).

---

## Project Progress & Key Verified Results (as of 2026-12-28)

| Milestone | Scope & Hardware | Headline Verified Result | Audit & Directory |
|---|---|---|---|
| **Part I: `Stage T` RNA-TBM Upper-Bound Breakthrough** (2026-12-25) | 4-layer 3D theoretical upper bound (`39 × 7,925`) + `Aligner-Omni` (`RiNALMo` + `Rfam Soft-PP` + `PairC2F` + `DualGeom` + `PairRidge15`) + `Protenix v0.5.0` hybrid & Route B (`val39`, `POST22_47`) | • 4-layer 3D upper bound: `22.51 → 14.53 → 9.79 → 7.58 → 4.91 Å`<br>• Pure TBM `val39`: Rank-1 **`14.00 Å`** (median `9.23 Å`, `-4.88 Å` vs NW) / Best@4 **`11.73 Å`**<br>• Strict 4-layer zero-exposure `<=2021-09-30` `POST22_47`: Rank-1 **`8.18 Å`** / Best@4 **`6.99 Å`** (`-3.26 Å` vs NW; novel single-chain `-6.70 Å`)<br>• Zero-param hybrid routing (`T3 ↔ Protenix v0.5.0`): `val39` **`13.65 Å`** (`-3.56 Å` vs native v0.5.0), `POST22_47` **`7.89 Å`** | `5,678 / 5,678` SHA-256 PASS · [`stage_t_rna_tbm_upperbound_20261225/`](stage_t_rna_tbm_upperbound_20261225/) |
| **Part II: `Stage M2` Time-Safe RNA Template Pack & `RNATemplateBridge`** (2026-12-25) | 964 keys / 1,237 RNA copies / 8,801 hits / 3,633 CIFs (`<=2021-09-30`, `Q-60d` cutoff) + Post-MSA `RNATemplateBridge` (`tri_wrapper` & `pair_conv`) on RTX 4090 | • 0 empty keys (`85.00%` median `C1'` cov), 4-layer anti-leakage + 0-PDB-overlap PairRidge15 refit<br>• Step-0 byte-identical parity (`A 10/10`, `B 7/7`, `C 4/4` PASS; `0.00000000` protein/cross-chain crosstalk) | `6,166 / 6,166` SHA-256 PASS · [`stage_m2_rna_template_package_20261225/`](stage_m2_rna_template_package_20261225/) |
| **Part III: `Ultra-RNA-Template` Phase 1 Dual-Track Bit-Exact Acceleration** (2026-12-28) | 3-party converged (`AGY × Codex #1 × Codex #2`), RTX 4090 `sm_89` CUDA (`--fmad=false`) + Xeon AVX-512 + 60 isolated dev-query exact CPU replay (`11` disjoint `TIMING_LOCK` windows) | • **Track 2 CUDA `mode=0` (19,728 pairs / 130M cells)**: **`0.911 ms`** (`267.46×` vs CPU4, `886×` vs CPU1) score-only; `14.24 ms` (`18.07×`) w/ path; **AVX-512 16-lane** `10.23 / 11.10 ms` (`24.18× / 18.94×`)<br>• **Track 2 CUDA `mode=2` 3D TM-kernel (12 × 8,199 = 98,388 pairs / 960M cells)**: **`6.394 ms`** (`~0.53 ms`/query!, **`137.23×`** vs CPU4, `496×` vs CPU1) score-only; `437.4 ms` (`2.70×`, pure kernel **`6.209 ms`**) w/ path<br>• **Track 1 CPU 60-dev Full-Evidence `A → B`**: **`1.458×` (1w) / `1.502×` (4w)** (P95 `-30.2%`, 22.0% fixed-point skips)<br>• **Track 1 Separate `std_only` `S → C`**: **`7.700×` (1w) / `5.916×` (4w)** (5.44% rows inspected)<br>• **Track 1 `Op-A/B` (109.2M elems)**: hot `25×–35×`; 4w shared-parallel build `Op-B 8×` **`2.082×`**<br>• **Parity**: **`0` `uint32` score diffs, `0` `int32` path diffs, `0` bitwise diffs across all 9.75M full-evidence & 109.25M operator elements!** | `1,041 / 1,041` SHA-256 PASS · [`ultra_rna_template_phase1_20261228/`](ultra_rna_template_phase1_20261228/) |
| **Part IV: `Ultra-RNA-Template` Phase 2 Dual-GPU Zero-Drift Acceleration** (2026-12-28) | 3-party converged (`AGY × Codex #1 × Codex #2`), RTX 4090 GPU 0 (`sm_89` reused pinned/page buffers, `mode=1`, `P=4×I=3` 3D Kabsch-DP) + CPU native C++ `B2/C2` + `Rfam` 4w exact sharding + GPU 1 `Infernal-GPU` probe (`11` disjoint `TIMING_LOCK` windows) | • **Track 2A CUDA v2 (borrowed-view reuse, 0 bit diff)**: `mode=0` w/ path **`2.165 ms (107.06×)`**, `mode=2` w/ path **`10.865 ms (101.40×)`** (`40×` faster than Phase 1's `437 ms`!), new bit-exact **`mode=1`** (6,928 real FP32 matrices / 73.3M cells, `cudaHostRegister` pinned input) **`16.196 ms (7.73×)`**<br>• **Track 2A Deterministic Full-Pool 3D Kabsch-DP (`12×8,199`, `P=4×I=3`, `1.18M` DP calls / `11.52B` cells)**: CPU4 `11,906 ms` → GPU 0 **`146.27 ms (81.87×, 12.19 ms/query)`** (`0 / 175.1M` path diffs, `max \|ΔTM\| = 0.0` vs CPU4, `≤ 4.11e-15` vs NumPy `kabsch_fit`)<br>• **Track 2B 60-dev Native C++ `B2 / C2` (0 bit diff across 30.3M checked elements)**: `B2` **`4.055×` (1w)**, `3.339×` (4w static, FAIL preserved honestly), **`4.224×` (4w dynamic dispatch, PASS: `21.99 s → 5.24 s`)**; `std_only` `C2` **`19.302×` (1w) / `14.479×` (4w, `1.43 s` = `23.8 ms/query`)**<br>• **Track 2B Exact 4w `Rfam` Sharding (4,178 CMs, `--cpu 0`)**: `dev240` **`2.817×` (PASS, 8/8 byte-identical)**; `dev60` `2.000×`<br>• **Track 2B GPU 1 `Infernal-GPU V4` Probe (114 CMs)**: **`NO-GO`** (`29 vs 53` hits due to `--notrunc -E 1` & `Z` semantic divergence, `43.3 s` vs `4.8 s` CPU `cmscan`) | `8,498 / 8,498` SHA-256 PASS · [`ultra_rna_template_phase2_20261228/`](ultra_rna_template_phase2_20261228/) |
| **Part V: `Ultra-RNA-Template` Phase 3 Unified `ultra_rtbm` (`ultra-tbm`) Package, Read-only `mmap` Cache & Diagnostics** (2026-12-28) | 3-party converged (`AGY × Codex #1 × Codex #2`), sibling package to [`ultra_rmsa`](https://github.com/AshHuHK/Ultra-RNA-MSA/tree/main/ultra_rmsa) (`pyproject.toml` + `ultra_rtbm/` + `tests/`), RTX 4090 GPU 0 + Xeon CPU (`45` disjoint `TIMING_LOCK` windows) | • **Installable `ultra_rtbm` / `ultra-tbm` CLI + `RTBMEngine` Python API**: contract-isolated (`full_evidence`, `std_only`, `rfam`, `search3d`, `build-cache`, `inspect`), CPU-only zero CUDA/Torch import, unique `run_id` + atomic `run_manifest.json`, **20/20** offline tests + **39/39** adversarial checks + **13,104** snapshot files 0 diff<br>• **Zero wrapper degradation**: `full_evidence` 1w `+0.06%` / 4w **`-0.96%`** (`5.024 → 4.976 s`); `std_only` 1w `+0.22%` / 4w `+2.85%`; `rfam` `dev240` `+6.90%`<br>• **Immutable Read-Only `mmap` Cache (`1.315 GB` core tables, 7,695 pool rows — default-enabled PASS)**: 4w cold batch **`1.253×` (`full_evidence`) / `1.524×` (`std_only`)**, 6-key single-query fresh cold medians **`57.1%–73.8%` / `56.3%–61.6%`**, warm overhead `≤1.47%`, breaks even in 7 cold batches, 4w PSS `-16.4%`<br>• **Bundled `search3d` (`12×8,199`, `P=4×I=3`, lease-guarded borrowed views)**: 6-rep AB/BA **`147.866 ms`** median / **`152.689 ms`** P95 (**`78.789×`** vs CPU4), `0 / 175.1M` path diffs, `max \|ΔTM\| = 2.92e-14` vs NumPy, zero-env GPU 0 auto-resolution verified<br>• **Empirical Bottleneck Dissection**: `B2` `classify` (`96.6%` covered) = `64.0%` `affine` (`193,942` matrices / `6.759 GB`) + **`26.6%` `pre_u` GEMM**; `pack` (`98.4%` covered) = **`41.7%` `medoid` SVD**; `Rfam` `cmscan --timeF1` proves F1 is only **`4.0%` (`0.588 s / 14.78 s`)** on `dev240` (`s2800` alone takes `8.98 s` post-SSV vs `0.01 s` `--timeF1`) | `15,735 / 15,735` SHA-256 PASS · [`ultra_rtbm/`](ultra_rtbm/), [`ultra_rna_template_phase3_20261228/`](ultra_rna_template_phase3_20261228/) |

---

## Unified CLI & Python API (`ultra-tbm`, sibling to `ultra-rmsa`)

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
ultra-tbm search --contract full_evidence --mode exact --workers 4 --key 2LJJ_A
ultra-tbm search --contract std_only      --mode exact --workers 4

# 4. Run exact 4-worker Rfam scan + family-level cmalign + projection
ultra-tbm rfam --mode exact --workers 4 --panel dev240

# 5. Run deterministic P=4xI=3 full-pool 3D Kabsch-DP search (GPU 0 auto or CPU4 ref)
ultra-tbm search3d --mode deterministic --backend auto --panel /path/to/mode2_panel_12x8199.npz

# 6. Run contract, cache-damage, lease & zero-CUDA unit tests (20/20 PASS)
python3 -m unittest discover -s tests -v
```

---

## Repository Layout

```text
RNA-TBM/
├── README.md
├── .gitignore
├── pyproject.toml                             # Installable `ultra-rtbm` package (`ultra-tbm` CLI)
├── ultra_rtbm/                                # Unified Python orchestrator (sibling to Ultra-RNA-MSA/ultra_rmsa)
│   ├── cli.py / api.py / assets.py            # Contract-isolated CLI, RTBMEngine, SHA-256 verified asset discovery
│   ├── cache.py / pool.py / search.py / native.py / standard.py / reference.py / rfam.py
│   └── geom3d_engine.py / geom3d_adapter.py   # Bundled 3A deterministic 3D Kabsch-DP adapter (CPU4 & CUDA, lease-guarded)
├── tests/test_contracts.py                    # 20 contract, cache-damage, lease, concurrent-lock & zero-CUDA tests
├── ultra_rna_template_phase3_20261228/        # Phase 3 Final Report, 3-way Frozen Spec, Audit, Track 3A/3B evidence & SHA256SUMS
├── ultra_rna_template_phase2_20261228/        # Phase 2 Dual-GPU Zero-Drift Acceleration (CUDA v2 + 3D Kabsch + Native B2/C2 + Rfam)
├── ultra_rna_template_phase1_20261228/        # Phase 1 Dual-Track Bit-Exact CPU + CUDA/AVX-512 Acceleration
├── stage_m2_rna_template_package_20261225/    # Strictly time-safe M2 RNA template pack + RNATemplateBridge
└── stage_t_rna_tbm_upperbound_20261225/       # 4-layer 3D upper bound, Aligner-Omni, Route B, POST22_47 eval
```

---

## Next Planned Milestones (Phase 4 Roadmap — Grounded in Phase 3 Profiling)

1. **Joint `B2` Acceleration (`affine` `64.0%` + `pre_u` GEMM `26.6%` + `medoid` `41.7%` of `pack`)**: Phase 3's 96.6%/98.4% mutually-exclusive profile showed that accelerating `mode=1` DP alone cannot break the `pre_u` (`4.48 s`) + `medoid` (`1.67 s`) floor; Phase 4 targets joint GPU/SIMD acceleration of `affine + pre_u` and deterministic C++ `medoid` SVD under strict 0-bit-diff gates (`≥1.25×` over dynamic 4w CPU `B2`).
2. **`Rfam` Dynamic Query Work-Stealing & Post-F1 Acceleration**: Phase 3's `cmscan --timeF1` diagnostic proved F1/SSV is only **`4.0%` (`0.588 s / 14.78 s`)** on `dev240` while a single straggler (`s2800`) spends `8.98 s` post-SSV — ruling out standalone GPU SSV prefilters (Amdahl cap `1.04×`) and prioritizing per-query dynamic work-stealing across workers + post-F1 (`F2–F6` / `CYK`) acceleration.
3. **Separately Approved Biological 3D Reranking Study (`Protenix v0.5.0`)**: evaluate `ultra-tbm search3d` (`12 ms/query` full-pool 3D alignment) on strictly zero-leakage frozen `val39` / `POST22_47` using deployable predicted query coordinates, strictly separated from zero-drift speed benchmarks.

---

## Reproducibility Note

Large binary caches (`*.npy`, `*.npz`, `*.so`, `*.cif`, model checkpoints) are excluded via `.gitignore`. All exact input/output hashes, build scripts (`track2_cuda_affine/build.sh`, `avx512.sh`, `REPRODUCE.md`), and step-by-step replay commands (`track1_cpu_exact/TRACK1_SUMMARY.md`) are preserved verbatim.
