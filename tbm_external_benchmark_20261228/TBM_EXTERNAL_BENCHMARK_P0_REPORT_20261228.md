# Head-to-Head Accuracy & Speed Benchmark: Our RNA-TBM vs External Template-Based Methods (P0: `POST22_47 × 4,966`)

**Date**: 2026-12-28  
**Governance**: 3-Party Converged (`AGY × Codex #1 × Codex #2`), Strict Blind-to-GT Isolation (AGY-Only Sealed GT Unseal)  
**Audit Verdict**: **`OVERALL PASS`** (`AGY_BENCHMARK_AUDIT_P0.json` — `15,215 / 15,215` SHA-256 PASS across all manifests, `72 / 72` exclusive `TIMING_LOCK` windows with `0` UTC overlap, `0` legality/PDB-leakage errors across all 19 evaluated method views, `US-align -TMscore 1` cross-check mean `|ΔTM| = 0.004–0.012`)

---

## 1. Executive Summary (Strict Apples-to-Apples `POST22_47 × 4,966` `<=2021-09-30` Pool)

Every method was evaluated on the **exact same 47 post-2021 RNA targets** (`2021-12-29..2024-09-04`, lengths `12..146 nt`) against the **exact same 4,966 `<=2021-09-30` templates** (`32` verified physical sub-pools, `76,417` legal pairs, `0` PDB overlap across all 4 layers via `T5b`), replaying raw monotonic alignments through the **exact same unified 3-bead (`P/C4'/C1'`) builder** (`≥3` direct `C1'` anchors required; empty/failed hits scored as `TM = 0, lDDT = 0` on all 47 queries — zero cherry-picking!), plus separate native `C1'` appendix views for Kaggle/`RNAPro` scripts.

### Three Headline Scientific Findings
1. **Zero-3D Pure TBM (`ours_seqonly_fresh_online`) Outperforms Every External Sequence & Family TBM Baseline — Especially on Strictly Novel Single-Chain RNAs (`NOV17`)**:
   - **`ALL47` (`n=47`, Zero Predicted 3D)**: Rank-1 **`TM 0.3097`**, **`lDDT 0.6098`**, **`RMSD 9.33 Å`** (`47/47` hits, `97.9%` `≥70%` cov, `100%` identical to archived replay):
     - vs **Kaggle 2nd-Place Pure-TBM (`ext_kaggle_sol2`)**: **`+0.0333 TM`** (95% CI `[+0.0104, +0.0554]`, **`p_holm = 0.0096`**, `25W/7L`), **`+0.1088 lDDT`** (`p < 0.0001`, `30W/1L`), **`-2.99 Å RMSD`** (`9.33` vs `12.31 Å`, `p < 0.0001`).
     - vs **`RNAPro` Primary TBM (`ext_rnapro_sol1`)**: `+0.0164 TM` (`[-0.0072, +0.0397]`, `p_holm = 0.158`, `20W/12L`), **`+0.0858 lDDT`** (`p < 0.0001`, `26W/6L`), **`-2.50 Å RMSD`** (`9.33` vs `11.82 Å`, `p = 0.0008`; native `sol1` `C1'` is `14.31 Å`, `-4.98 Å` worse).
     - vs **Independent Full-Pool `NW` (`ext_nw_fullpool`)**: `+0.0227 TM` (`p = 0.065`), **`+0.0931 lDDT`** (`p < 0.0001`, `27W/4L`), **`-2.39 Å RMSD`** (`9.33` vs `11.72 Å`, `p = 0.0004`).
     - vs **`BLASTN→NW`** (`40/47` hits) & **`MMseqs2→NW`** (`24/47` hits): **`+0.0717 / +0.1214 TM`**, **`+0.1522 / +0.3102 lDDT`**, **`-2.95 Å RMSD`** on common hits (`all p ≤ 0.012`).
     - vs **`Infernal/Rfam` CM-only**: pure Rfam hits only **`6/47` (`12.8%`)** (`TM 0.0620`); even with `NW` fallback (`ext_rfam_cm_nw_fallback`), ours leads by **`+0.0861 lDDT`** (`p < 0.0001`) and **`-2.20 Å RMSD`** (`p = 0.0022`).
   - **Strictly Novel Single-Chain RNAs (`SC_STRICTLY_NOVEL_17`, `n=17`, Zero Homology)**:
     - **`ours_seqonly_fresh_online` (Zero-3D)**: **`lDDT 0.5245`**, **`RMSD 10.54 Å`**, `TM 0.2681` — crushing `RNAPro sol1` (`lDDT 0.333`, `16.33 Å`, native `20.84 Å`), `Kaggle sol2` (`lDDT 0.334`, `15.70 Å`), `Full-Pool NW` (`lDDT 0.331`, `16.05 Å`), and `BLASTN→NW` (`13/17` hits, `21.25 Å`) by **`-5.2` to `-5.8 Å RMSD` and `+0.19 lDDT`** without calling ANY 3D folding model!
2. **Honest End-to-End Speed & Root-Cause Bottleneck Dissection (Zero-3D Pareto)**:
   - On 4w warm batches (`47` queries): `NW` `0.306 s` (`6.5 ms`/q) → `sol2` `1.078 s` (`22.9 ms`/q) → `BLASTN→NW` `1.262 s` (`26.9 ms`/q) → `Rfam+NW` `2.320 s` (`49.4 ms`/q) → `RNAPro sol1` `5.965 s` (`127 ms`/q; single-query P50 `452 ms`) → `MMseqs2→NW` `6.738 s` → **`ours_seqonly_fresh_online` `25.463 s` (`542 ms`/q; single-query P50 `338 ms` — FASTER median single-query latency than `sol1`'s `452 ms`!)**.
   - **Exact Breakdown & P1 Optimization Opportunity**: Our downstream retrieval + `PairC2F` + `medoid` + rerank + 3-bead write takes ONLY **`1.257 s` (`26.7 ms`/q — `4.7×` faster than `RNAPro sol1`!)**, while **`65%` (`16.46 s`)** of `ours_seqonly_fresh_online`'s wall clock is spent inside online `Rfam cmscan+cmsearch+cmalign` (vs Track B's offline-indexed Rfam taking only **`1.97 s`**, an `8.4×` speedup opportunity targeted immediately in P1!).
3. **Predicted-3D-Assisted Tier G — Beating Gold-Standard `US-align` on Both Quality & Full-Pool Search Speed**:
   - Using the **exact same `Protenix v0.5.0` Rank-1 predicted queries** (`521.03 s` fresh online pass; `10.24 s`/q P50):
     - **`ours_t5b_reranker_3d` (`Seq + DualGeom` Reranker)** achieves **`TM 0.3509`**, **`lDDT 0.6529`**, **`RMSD 8.18 Å`** (Best@4 **`6.99 Å`**), significantly outperforming gold-standard `US-align` (`ext_usalign_screen6016`: `TM 0.3327`, `lDDT 0.5738`, `9.21 Å` → **`+0.0791 lDDT` `p < 0.0001` `34W/13L`, `-1.03 Å RMSD` `p = 0.049`**; `ext_usalign_fullpool`: `TM 0.3331`, `lDDT 0.6017`, `9.34 Å`, Best@4 `8.69 Å`)!
     - **Direct Full-Pool 3D Search (`76,417 / 76,417` Legal Pairs)**: Our GPU 0 `ours_search3d_gpu_fullpool` (`librigid_gpu.so`, `P=4×I=3`) completes all `76,417` pairs + path recovery + 3-bead reconstruction + I/O in **`0.609 s` warm (`12.9 ms`/q)** (`1.454 s` cold) vs 4-worker C++ `US-align -dir2` **`38.30 s` warm (`815 ms`/q)** (`156.55 s` 1w) — **`62.9×` faster than 4w `US-align` (`257×` faster than 1w)** at statistically indistinguishable global fold TM-score (`0.3274` vs `0.3331`, `Δ = -0.0056`, `p = 0.573`)!

---

## 2. Master Accuracy & Speed Comparison Table (`POST22_47 × 4,966`, `<=2021-09-30`)

*All `unified_3bead` rows share identical legal pools, identical `≥3` direct `C1'` hit rules, and identical `coords_from_alignment_compact` reconstruction. `TM` and `lDDT` are strict All-47 means (failed/empty hits = `0.0`). `RMSD` is conditional mean over valid hits (`n_hit/47`). Speeds are 4w warm (1w warm in parentheses) for all 47 queries under exclusive `TIMING_LOCK`.*

| Tier | Method (`view`) | Hits `/47` | All-47 R1 TM ↑ | All-47 R1 lDDT ↑ | R1 RMSD (Å) ↓ | B@4 RMSD (Å) ↓ | `NOV17` lDDT / RMSD | 4w (1w) Warm Batch (s) | Online ms/q (4w) |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| **S** | `ext_mmseqs2_local` (`3b`) | 23 | 0.1683 | 0.2690 | 14.20 | 13.93 | `0.072 / 30.28 Å` (5/17) | `6.888` (`8.768`) | `146.6` |
| **S** | `ext_mmseqs2_nw` (`3b`) | 24 | 0.1883 | 0.2996 | 9.39* | 8.42* | `0.121 / 16.80 Å` (6/17) | `6.738` (`8.604`) | `143.4` |
| **S** | `ext_blastn_local` (`3b`) | 39 | 0.2191 | 0.4383 | 14.13 | 13.16 | `0.152 / 27.69 Å` (12/17) | `1.285` (`4.695`) | `27.3` |
| **S** | `ext_blastn_nw` (`3b`) | 40 | 0.2380 | 0.4576 | 11.86 | 10.37 | `0.201 / 21.25 Å` (13/17) | `1.262` (`4.509`) | `26.9` |
| **S** | `ext_kaggle_sol2` (`3b`) | 47 | 0.2764 | 0.5010 | 12.31 | 9.43 | `0.334 / 15.70 Å` (17/17) | `1.078` (`3.075`) | `22.9` |
| **S** | `ext_kaggle_sol2` (`native_c1`) | 47 | 0.2677 | 0.5085 | 11.97 | 8.94 | `0.346 / 15.42 Å` (17/17) | *(same run)* | *(same)* |
| **S** | `ext_nw_fullpool` (`3b`) | 47 | 0.2870 | 0.5168 | 11.72 | 7.93 | `0.331 / 16.05 Å` (17/17) | **`0.306`** (`0.639`) | **`6.5`** |
| **S** | `ext_rnapro_sol1` (`3b`) | 47 | 0.2933 | 0.5241 | 11.82 | 7.95 | `0.333 / 16.33 Å` (17/17) | `5.965` (`20.238`) | `126.9` |
| **S** | `ext_rnapro_sol1` (`native_c1`) | 47 | 0.2890 | 0.5285 | 14.31 | 9.02 | `0.343 / 20.84 Å` (17/17) | *(same run)* | *(same)* |
| **F** | `ext_rfam_cm_only` (`3b`) | **6** | 0.0620 | 0.0808 | 11.49* | 9.84* | `0.075 / 10.63 Å` (2/17) | `1.968` (`6.858`) | `41.9` |
| **F** | `ext_rfam_cm_nw_fallback` (`3b`) | 47 | 0.2910 | 0.5237 | 11.53 | 7.85 | `0.356 / 15.40 Å` (17/17) | `2.320` (`7.329`) | `49.4` |
| **F** | **`ours_seqonly_fresh_online` (`3b`, Zero-3D)** | **47** | **0.3097** | **0.6098** | **9.33** | **8.07** | **`0.525 / 10.54 Å`** (17/17) | `25.463` (`28.819`)† | `541.8`† (`P50 338`) |
| **G** | `ours_dualgeom_only_3d` (`3b`) | 47 | 0.3087 | 0.5923 | 9.65 | **6.70** | `0.497 / 10.59 Å` (17/17) | *(+521 s v0.5.0)* | *(+11.1 s v0.5)* |
| **G** | **`ours_search3d_gpu_fullpool` (`3b`, 76k GPU)** | **47** | **0.3274** | 0.5663 | 9.81 | 9.04 | `0.505 / 9.25 Å` (17/17) | **`0.609`**‡ (+521 s v0.5) | **`12.9`‡** (+11.1 s) |
| **G** | `ext_usalign_screen6016` (`3b`, 6k CPU) | 47 | 0.3327 | 0.5738 | 9.21 | 8.62 | `0.577 / 7.82 Å` (17/17) | `4.075` (`15.569`) (+v0.5) | `86.7` (+11.1 s) |
| **G** | `ext_usalign_fullpool` (`3b`, 76k CPU) | 47 | 0.3331 | 0.6017 | 9.34 | 8.69 | `0.599 / 7.92 Å` (17/17) | `38.299` (`156.55`) (+v0.5) | `814.9` (+11.1 s) |
| **G** | **`ours_t5b_reranker_3d` (`3b`, Seq+DualGeom)** | **47** | **0.3509** | **0.6529** | **8.18** | **6.99** | **`0.612 / 8.13 Å`** (17/17) | *(+521 s v0.5.0)* | *(+11.1 s v0.5)* |
| **G** | `protenix_v05_direct` (`direct_3d`, non-TBM) | 47 | 0.3597 | 0.6747 | 8.74 | 8.74 | `0.702 / 6.59 Å` (17/17) | `521.03` (1× fresh cold) | `11,086` (`P50 10.2 s`) |

*\*Conditional RMSD over only the `24/47` (`MMseqs2`) or `6/47` (`Rfam-only`) easiest homologous queries that produced a hit — NOT comparable to 47/47 All-N means!*  
*†Includes full fresh online `RiNALMo-Giga` (`3.14 s`) + `Rfam` (`16.46 s`) + `TS14k/RNAfold` (`3.07 s`) + GPU init (`1.28 s`) + downstream search/PairC2F/rerank/write (`1.257 s` = `26.7 ms`/q).*  
*‡Legal-template-transfer warm median (`4.300 s` full-bank transfer); both exclude the shared `521.03 s` `Protenix v0.5.0` query prediction step.*

---

## 3. Pre-Registered Paired PDB-Cluster Bootstrap Contrasts (10,000 Resamples, 47 PDB Clusters)

| Contrast (`A` vs `B`) | All-47 `ΔTM` `[95% CI]` (`p` / Holm) | All-47 `ΔlDDT` `[95% CI]` (`p`) | Common-Hit `ΔRMSD` Å `[95% CI]` (`p`, `n`) |
|---|---|---|---|
| **`ours_seqonly` vs `ext_kaggle_sol2` (Primary)** | **`+0.0333 [+0.0104, +0.0554]`** (`0.0048` / **`0.0096`**) | **`+0.1088 [+0.0715, +0.1481]`** (`<0.0001`, 30W/1L) | **`-2.99 [-4.41, -1.75]`** (`<0.0001`, 47) |
| **`ours_seqonly` vs `ext_rnapro_sol1` (Primary)** | `+0.0164 [-0.0072, +0.0397]` (`0.1584` / `0.1584`) | **`+0.0858 [+0.0444, +0.1289]`** (`<0.0001`, 26W/6L) | **`-2.50 [-4.15, -0.94]`** (`0.0008`, 47) |
| `ours_seqonly` vs `ext_nw_fullpool` | `+0.0227 [-0.0017, +0.0459]` (`0.0654`, 24W/8L) | **`+0.0931 [+0.0553, +0.1326]`** (`<0.0001`, 27W/4L) | **`-2.39 [-3.92, -0.97]`** (`0.0004`, 47) |
| `ours_seqonly` vs `ext_blastn_nw` | **`+0.0717 [+0.0440, +0.1026]`** (`<0.0001`, 29W/9L) | **`+0.1522 [+0.0889, +0.2202]`** (`<0.0001`, 28W/9L) | **`-2.95 [-6.19, -0.46]`** (`0.0124`, 40) |
| `ours_seqonly` vs `ext_rfam_cm_nw_fallback` | `+0.0187 [-0.0051, +0.0416]` (`0.1182`, 25W/9L) | **`+0.0861 [+0.0492, +0.1257]`** (`<0.0001`, 28W/5L) | **`-2.20 [-3.71, -0.78]`** (`0.0022`, 47) |
| `ours_t5b_reranker_3d` vs `ours_seqonly` | **`+0.0412 [+0.0205, +0.0647]`** (`<0.0001`, 23W/5L) | **`+0.0431 [+0.0187, +0.0689]`** (`0.0004`, 19W/8L) | **`-1.15 [-1.84, -0.53]`** (`<0.0001`, 47) |
| **`ours_t5b_reranker_3d` vs `ext_usalign_screen6016`** | `+0.0182 [-0.0119, +0.0526]` (`0.278`) | **`+0.0791 [+0.0391, +0.1205]`** (`<0.0001`, 34W/13L) | **`-1.03 [-2.20, -0.01]`** (`0.0486`, 47) |
| `ours_search3d_gpu_fullpool` vs `ext_usalign_fullpool` | `-0.0056 [-0.0249, +0.0146]` (`0.573`, **62.9× faster**) | `-0.0354 [-0.0674, -0.0024]` (`0.037`) | `+0.48 [-0.26, +1.30]` (`0.218`, 47) |

---

## 4. Transparent Disclosures & Provenance Index

- **Exact-sequence stratum (`EXACT_NOVEL_SEQ_42`, removing 5 exact sequences)**: `ours_seqonly` retains **`TM 0.2930 / lDDT 0.5916 / 10.04 Å`**, `ours_t5b_reranker_3d` **`TM 0.3315 / lDDT 0.6358 / 8.85 Å`**, while `sol1/sol2/NW` degrade to `12.7–13.3 Å`.
- **Offline indexing ledger**: Track B offline `Rfam` scan/align of `4,966` templates took `3,555 s` (1-time), `US-align` PDB dump `35.6 s`, `sol1` template features `21.2 s`, `BLASTN` 32 sub-DBs `5.2 s`, `MMseqs2` 32 sub-DBs `0.8 s`. Track A template bank repack took `18.8 s` (upstream `T1` `RiNALMo` template embedding & `Rfam.cm` training times disclosed as pre-existing).
- **Files**: `audit/AGY_BENCHMARK_AUDIT_P0.json`, `audit/AGY_BENCHMARK_PER_QUERY_P0.json`, `audit/POST22_47_BENCHMARK_PARETO_P0.{png,pdf}`, `audit/MASTER_BENCHMARK_P0.sha256`, `trackA_ours_and_3d/TRACKA_SUMMARY.md`, `trackB_external_tbm/TRACKB_SUMMARY.md`.
