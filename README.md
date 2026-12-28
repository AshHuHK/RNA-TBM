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

---

## Repository Layout

```text
RNA-TBM/
├── README.md
├── .gitignore
├── ultra_rna_template_phase2_20261228/        # Phase 2 Dual-GPU Zero-Drift Acceleration (CUDA v2 + 3D Kabsch + Native B2/C2 + Rfam)
│   ├── ULTRA_RNA_TEMPLATE_PHASE2_FINAL_REPORT_20261228.md
│   ├── phase2_discussion/                     # 3-way converged PHASE2_FROZEN_SPEC_v1.md + SHA256
│   ├── audit/                                 # PHASE2_FROZEN_MANIFEST.json, AGY_INDEPENDENT_AUDIT_P2.json, MASTER_PHASE2.sha256
│   ├── track2a_cuda_v2/                       # Reused buffers, bit-exact mode=1, 146ms P=4×I=3 3D Kabsch-DP (CUDA + C++ ref)
│   └── track2b_e2e_and_rfam/                  # Native C++ pair_c2f_exact.cpp, dynamic dispatch, exact 4w Rfam, GPU 1 probe
├── ultra_rna_template_phase1_20261228/        # Phase 1 Dual-Track Bit-Exact CPU + CUDA/AVX-512 Acceleration
│   ├── ULTRA_RNA_TEMPLATE_PHASE1_FINAL_REPORT_20261228.md
│   ├── discussion/                            # Anti-anchoring R1/R2 memos, PHASE1_FROZEN_SPEC_v1.md, SHA256
│   ├── audit/                                 # PHASE1_FROZEN_MANIFEST.json, AGY_INDEPENDENT_AUDIT.json
│   ├── track1_cpu_exact/                      # 60-dev A/B/C + Op-A/B source, logs, parity JSON, SHA256SUMS
│   └── track2_cuda_affine/                    # Standalone sm_89 ultra_affine.cu + avx512.cpp + bench + parity
├── stage_m2_rna_template_package_20261225/    # Strictly time-safe M2 RNA template pack + RNATemplateBridge
└── stage_t_rna_tbm_upperbound_20261225/       # 4-layer 3D upper bound, Aligner-Omni, Route B, POST22_47 eval
```

---

## Next Planned Milestones (Phase 3 Roadmap)

1. **Zero-Miss GPU Ungapped SSV Prefilter for `Rfam.cm`** (resolving Track `2B-3`'s `NO-GO`): extract all 4,178 first-stage HMM filters from `Rfam.cm` (few MB resident in VRAM) to filter out 95%–99% of irrelevant CMs in `<1 ms` with **0 misses**, then replay exact native `cmscan --rfam --cut_ga --toponly` + `cmalign` for 100% byte-identical `rfam_pp.json` at sub-second speed.
2. **Eliminate `B2`'s Remaining `75.5%` `classify_s` Bottleneck (`17.27 s / 22.86 s` on 1w)**: accelerate per-query batched `mode=1` inside `pair_c2f_exact.cpp` via AVX-512 anti-diagonal SIMD (CPU-only path) and per-query batched `libultra_affine_v2.so` + `cudaHostRegister` (GPU path), targeting `<7 s` (1w) and `<2 s` (4w) full-evidence 60-dev runtime.
3. **Production Integration of `146 ms` Full-Pool 3D Kabsch-DP (`2A-3`, `81.87×`)**: wire `librigid_gpu.so` (`12.19 ms/query` across all 8,199 templates) into Stage T / Stage M2 structural template reranking and evaluate downstream 3D RMSD/TM gains with `Protenix v0.5.0`.

---

## Reproducibility Note

Large binary caches (`*.npy`, `*.npz`, `*.so`, `*.cif`, model checkpoints) are excluded via `.gitignore`. All exact input/output hashes, build scripts (`track2_cuda_affine/build.sh`, `avx512.sh`, `REPRODUCE.md`), and step-by-step replay commands (`track1_cpu_exact/TRACK1_SUMMARY.md`) are preserved verbatim.
