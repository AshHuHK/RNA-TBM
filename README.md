# RNA-TBM & Ultra-RNA-Template

High-accuracy **RNA Template-Based Modeling (RNA-TBM)**, strictly time-safe **Protenix RNA Template Bridge (`Stage M2`)**, and **bit-exact CPU + CUDA (`sm_89`) / AVX-512 acceleration (`Ultra-RNA-Template`)** — companion repository to [`Ultra-RNA-MSA`](https://github.com/AshHuHK/Ultra-RNA-MSA/) and [`RFM`](https://github.com/AshHuHK/RFM).

---

## Project Progress & Key Verified Results (as of 2026-12-28)

| Milestone | Scope & Hardware | Headline Verified Result | Audit & Directory |
|---|---|---|---|
| **Part I: `Stage T` RNA-TBM Upper-Bound Breakthrough** (2026-12-25) | 4-layer 3D theoretical upper bound (`39 × 7,925`) + `Aligner-Omni` (`RiNALMo` + `Rfam Soft-PP` + `PairC2F` + `DualGeom` + `PairRidge15`) + `Protenix v0.5.0` hybrid & Route B (`val39`, `POST22_47`) | • 4-layer 3D upper bound: `22.51 → 14.53 → 9.79 → 7.58 → 4.91 Å`<br>• Pure TBM `val39`: Rank-1 **`14.00 Å`** (median `9.23 Å`, `-4.88 Å` vs NW) / Best@4 **`11.73 Å`**<br>• Strict 4-layer zero-exposure `<=2021-09-30` `POST22_47`: Rank-1 **`8.18 Å`** / Best@4 **`6.99 Å`** (`-3.26 Å` vs NW; novel single-chain `-6.70 Å`)<br>• Zero-param hybrid routing (`T3 ↔ Protenix v0.5.0`): `val39` **`13.65 Å`** (`-3.56 Å` vs native v0.5.0), `POST22_47` **`7.89 Å`** | `5,678 / 5,678` SHA-256 PASS · [`stage_t_rna_tbm_upperbound_20261225/`](stage_t_rna_tbm_upperbound_20261225/) |
| **Part II: `Stage M2` Time-Safe RNA Template Pack & `RNATemplateBridge`** (2026-12-25) | 964 keys / 1,237 RNA copies / 8,801 hits / 3,633 CIFs (`<=2021-09-30`, `Q-60d` cutoff) + Post-MSA `RNATemplateBridge` (`tri_wrapper` & `pair_conv`) on RTX 4090 | • 0 empty keys (`85.00%` median `C1'` cov), 4-layer anti-leakage + 0-PDB-overlap PairRidge15 refit<br>• Step-0 byte-identical parity (`A 10/10`, `B 7/7`, `C 4/4` PASS; `0.00000000` protein/cross-chain crosstalk) | `6,166 / 6,166` SHA-256 PASS · [`stage_m2_rna_template_package_20261225/`](stage_m2_rna_template_package_20261225/) |
| **Part III: `Ultra-RNA-Template` Phase 1 Dual-Track Bit-Exact Acceleration** (2026-12-28) | 3-party converged (`AGY × Codex #1 × Codex #2`), RTX 4090 `sm_89` CUDA (`--fmad=false`) + Xeon AVX-512 + 60 isolated dev-query exact CPU replay (`11` disjoint `TIMING_LOCK` windows) | • **Track 2 CUDA `mode=0` (19,728 pairs / 130M cells)**: **`0.911 ms`** (`267.46×` vs CPU4, `886×` vs CPU1) score-only; `14.24 ms` (`18.07×`) w/ path; **AVX-512 16-lane** `10.23 / 11.10 ms` (`24.18× / 18.94×`)<br>• **Track 2 CUDA `mode=2` 3D TM-kernel (12 × 8,199 = 98,388 pairs / 960M cells)**: **`6.394 ms`** (`~0.53 ms`/query!, **`137.23×`** vs CPU4, `496×` vs CPU1) score-only; `437.4 ms` (`2.70×`, pure kernel **`6.209 ms`**) w/ path<br>• **Track 1 CPU 60-dev Full-Evidence `A → B`**: **`1.458×` (1w) / `1.502×` (4w)** (P95 `-30.2%`, 22.0% fixed-point skips)<br>• **Track 1 Separate `std_only` `S → C`**: **`7.700×` (1w) / `5.916×` (4w)** (5.44% rows inspected)<br>• **Track 1 `Op-A/B` (109.2M elems)**: hot `25×–35×`; 4w shared-parallel build `Op-B 8×` **`2.082×`**<br>• **Parity**: **`0` `uint32` score diffs, `0` `int32` path diffs, `0` bitwise diffs across all 9.75M full-evidence & 109.25M operator elements!** | `1,041 / 1,041` SHA-256 PASS · [`ultra_rna_template_phase1_20261228/`](ultra_rna_template_phase1_20261228/) |

---

## Repository Layout

```text
RNA-TBM/
├── README.md
├── .gitignore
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

## Next Planned Milestones (Phase 2 Roadmap)

1. **Fused CUDA `mode=1` + `RiNALMo` FP16 Tensor-Core GEMM + `PairC2F` + Reused Pinned Host Buffer**: eliminate the remaining CPU bottleneck in `B` (`14.88 s` on 4w) and slash `mode=2` score+traceback wall-clock from `437 ms` (host page-fault bound) down to `~12–15 ms` (`~80–100×`).
2. **Integrate `Ultra-RNA-MSA` `Infernal-GPU V4` / Sharded Parallel `cmscan + cmalign`**: accelerate cold library construction's #1 bottleneck (`358.3 s`, `40.8%` of Stage M2 Step 1 build) with strict `rfam_pp.json` parity.
3. **Full-Pool 8,199-Chain GPU 3D Fold-Space Search (`A_DualGeom`)**: pair our `0.53 ms/query` CUDA `mode=2` kernel with batched GPU closed-form `3×3` Kabsch superposition and evaluate true biological RMSD/TM gains on `val39` and `POST22_47`.
4. **Adaptive Sub-Second Online Serving**: route tiny/single-pair queries to AVX-512 (`10–11 ms`) and batched/long queries to GPU (`<1–6 ms`), combined with `cuEquivariance`-accelerated `RNATemplateBridge`.

---

## Reproducibility Note

Large binary caches (`*.npy`, `*.npz`, `*.so`, `*.cif`, model checkpoints) are excluded via `.gitignore`. All exact input/output hashes, build scripts (`track2_cuda_affine/build.sh`, `avx512.sh`, `REPRODUCE.md`), and step-by-step replay commands (`track1_cpu_exact/TRACK1_SUMMARY.md`) are preserved verbatim.
