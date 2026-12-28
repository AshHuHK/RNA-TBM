# P1 Frozen Specification: Accelerated Zero-3D Pareto (`POST22_47`), Shared Top-20 Alignment Ablation, `nhmmer`, and Two-Panel Generalization (`val39 cut2021` & `val39 prior`)

**Date**: 2026-12-28  
**Governance**: Autonomous Next-Baton Execution (User-Approved `完成自主科研，自动推进下一棒`), building strictly on P0 (`AGY_BENCHMARK_AUDIT_P0.json` OVERALL PASS, `15,215/15,215` SHA-256, `72/72` locks 0 overlap).  
**Workspace Root**: `/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_tbm_benchmark_20261228/`

---

## 0. Hard Compliance, Isolation & Exclusive Lock Rules (Identical to P0)

1. **Strict Ground-Truth Isolation**:
   - **ONLY AGY** may open `audit/post22_47_gt_sealed.pkl` OR `p1_audit/val39_gt_sealed.pkl` (both `0600`).
   - **Codex #1 (P1 Track A)** and **Codex #2 (P1 Track B)** MUST NEVER open `post22_47_gt_sealed.pkl`, `val39_gt_sealed.pkl`, `val_queries_39.pkl`, `post22_47_queries.pkl`, `v961_reference_39.json`, `track_T3*/evaluation/`, `track_T5*/evaluation/`, `test_post2021_primary_SEALED.parquet`, or any `2025H2`/`2026` lockbox!
   - All P0 directories (`audit/`, `trackA_ours_and_3d/`, `trackB_external_tbm/`) and upstream directories (`work_tbm_upperbound_20261225/`, `work_ultra_rna_template_20261228/`, `/inspire/ssd/project/sais-bio/public/xiangwenkai/`) are **100% READ-ONLY**.
2. **Banned Models**: NO `Protenix v1.0.0`, NO `RNAPro` neural checkpoints, NO `Boltz` / post-2021 structural DL weights. Strictly `Protenix v0.5.0` (`<=2021-09-30`) ONLY.
3. **Exclusive Write Scopes**:
   - `p1_audit/` — AGY sole writer
   - `p1_trackA_ours_and_3d/` — Codex #1 sole writer (GPU 0, CPU `32-47,96-111`)
   - `p1_trackB_val39_external/` — Codex #2 sole writer (CPU ONLY `CUDA_VISIBLE_DEVICES=""`, CPU `48-63,112-127`)
4. **Exclusive P1 `TIMING_LOCK`**:
   - ALL official P1 timing runs MUST hold `fcntl.flock` on `p1_audit/TIMING_LOCK` in the parent process until ALL child processes exit, logging UTC start/end, PID, CPU affinity, GPU, and peak RSS into `p1_trackA_ours_and_3d/locks_p1_trackA.jsonl` or `p1_trackB_val39_external/locks_p1_trackB.jsonl`.
   - Ceiling per track: `≤4` workers, `≤6` total threads, `≤64 GiB` RSS, single-threaded BLAS, GPU 0 `≤18 GiB` VRAM (Track A only).

---

## 1. Frozen P1 Inputs (Verified via `p1_audit/P1_FROZEN_INPUTS.sha256`)

- **P0 Panel (`POST22_47 × 4,966`)**: Reuses `audit/frozen_inputs/{post22_47_blind_queries.json, templates_le2021_4966.pkl, legal_rows_by_query.json}` + `trackB_external_tbm/independent_nw_top20.json` + P0's verified `USalign` binary (`trackB_external_tbm/third_party/USalign/USalign`) and offline `4,966`-template Rfam index (`trackB_external_tbm/`).
- **P1 Panel 2 (`val39_cut2021`, `39 × 4,966` `<=2021-09-30`, `34` unique subpools, `54,730` legal pairs, `0` exact-seq / `0` PDB overlap)**:
  - `p1_audit/frozen_inputs/val39_blind_queries.{json,fa}` (39 queries, lengths `23..730 nt`, `35` unique PDBs, ZERO coordinates)
  - `p1_audit/frozen_inputs/legal_rows_val39_cut2021.json` (indexed `0..4965` into `audit/frozen_inputs/templates_le2021_4966.pkl`)
- **P1 Panel 3 (`val39_prior`, `39 × 7,925` per-query `< release_date`, `36` unique subpools, `86,027` legal pairs, `0` exact-seq / `0` PDB overlap)**:
  - `p1_audit/frozen_inputs/templates_prior_7925.{pkl,fa,_meta.json}` (exact `0..7924` row ordering)
  - `p1_audit/frozen_inputs/legal_rows_val39_prior.json`
- **Shared Contract**: Every bundle MUST use `audit/shared_eval_contract.py` (`write_method_bundle`, `reconstruct_3bead_unified`, `validate_native_c1`, `≥3 direct C1'` valid-hit rule).

---

## 2. P1 Track A Scope (`Codex #1` · `p1_trackA_ours_and_3d/` · GPU 0 + CPU `32-47,96-111`)

1. **First Action (Unblock Track B `US-align` on `val39`!)**:
   - Verify `p1_audit/P1_FROZEN_INPUTS.sha256` PASS.
   - Export the 39 blind `Protenix v0.5.0` Rank-1 predicted query `C1'` PDBs (`1..L`, atom `" C1'"`) + unrounded NPZs (selected purely by blind `ranking_score` from frozen `work_tbm_upperbound_20261225/track_T2_protenix_and_ts14k/protenix_v05_preds`, ZERO GT!) into `p1_trackA_ours_and_3d/shared_v05_val39_c1/` (`v05_val39_manifest.json` with SHA-256), plus bundle `bundles_val39/protenix_v05_direct_val39` (`view="direct_3d"`).
2. **P1-A1 (`POST22_47` Accelerated Zero-3D `SeqOnly` — Eliminating the `16.46 s` Online Rfam Bottleneck!)**:
   - Build **`bundles_post22/ours_seqonly_fast_offline_rfam`** (`view="unified_3bead"`): identical zero-3D `SeqOnly_PairRidge` algorithm (`sys.addaudithook` banning 3D files), replacing online template `cmsearch` with **offline-indexed Rfam template hits** (computed cleanly from frozen `4,966` templates or verified read-only from P0 Track B's offline Rfam table — ZERO query caching!), while still running fresh online **query `RiNALMo-Giga` + query `cmscan` (+ `cmalign` ONLY for queries hitting a family!) + query `TS14k/RNAfold` + search/PairC2F/rerank + unified 3-bead write**!
   - Also optionally integrate our audited AVX-512 / C++ affine kernels if 0-bit-exact parity holds!
   - Verify exact Rank-1 / Top-4 / coordinate parity vs P0 `ours_seqonly_fresh_online` (disclose any float/candidate diff honestly!). Measure under `p1_audit/TIMING_LOCK`: **1w & 4w cold (3×) + warm (1 warmup + 3×) + single-query P50/P95**, with full stage breakdown (`RiNALMo`, `Rfam`, `2D`, `downstream`)!
3. **P1-A2 (`POST22_47` Shared Independent-NW Top-20 Pure Alignment Ablation)**:
   - Using Track B's frozen `trackB_external_tbm/independent_nw_top20.json` (`47 × 20 = 940` fixed candidates), produce:
     - **`bundles_post22/ablation_nw20_pairc2f_nworder`** (re-aligning those exact 940 pairs with zero-3D `RiNALMo + Rfam + PairC2F`, keeping exact NW rank order to isolate pure alignment gain!)
     - **`bundles_post22/ablation_nw20_pairc2f_rerank`** (reranking those exact 940 pairs with frozen `T5b` pure-ridge weights to isolate pure rerank gain on identical candidates!)
4. **P1-A3 (`val39_cut2021` & `val39_prior` Full Bundles & GPU `search3d`)**:
   - Produce blind bundles (`view="unified_3bead"`) strictly forbidding GT:
     - `bundles_val39_cut2021/`: **`ours_seqonly_val39_cut2021`** (strict zero-3D, `T5b` pre-2021 weights), **`ours_t5b_reranker_3d_val39_cut2021`**, **`ours_search3d_gpu_val39_cut2021`** (`librigid_gpu.so` `P=4×I=3` on `shared_v05_val39_c1`).
     - `bundles_val39_prior/`: **`ours_seqonly_val39_prior`** (strict zero-3D, `T3` frozen pure weights), **`ours_t3_reranker_3d_val39_prior`** (`T3` frozen pre-mosaic 20-candidate reranker), **`ours_search3d_gpu_val39_prior`** (`librigid_gpu.so` `P=4×I=3` on `shared_v05_val39_c1`).
   - **Handling `template length > 768 nt` in `search3d` (`val39` max legal template = 1,400 / 1,454 nt)**: Explicitly count legal pairs with `len > 768`; NEVER silently drop them — score `len > 768` pairs on CPU with exact same `P=4×I=3` rigid-DP routine (or log exact covered/fallback counts clearly in `extra_meta`)!
   - Under `p1_audit/TIMING_LOCK`, measure 4w (and 1w) cold (3×) + warm (1+3×) timing for `ours_seqonly_val39_cut2021` (fresh online using offline-indexed Rfam!) and `ours_search3d_gpu_val39_{cut2021,prior}`!
5. **Deliverables**: All bundles, `shared_v05_val39_c1/`, `timings_p1_trackA.jsonl`, `locks_p1_trackA.jsonl`, `P1_TRACKA_SUMMARY.md`, `REPRODUCE.md`, and self-verified `SHA256SUMS`. Release GPU 0.

---

## 3. P1 Track B Scope (`Codex #2` · `p1_trackB_val39_external/` · CPU ONLY `48-63,112-127`)

1. **P1-B1 (`POST22_47` `nhmmer` + Shared Independent-NW Top-20 Alignment Ablation)**:
   - Verify `p1_audit/P1_FROZEN_INPUTS.sha256` PASS.
   - Add **`bundles_post22/ext_nhmmer_local`** & **`bundles_post22/ext_nhmmer_nw`** (`rnapro/bin/nhmmer 3.4`, exact 32 legal subpools, plus strand, preserve zero hits) with 1w/4w cold (3×) + warm (1+5×) timing under `p1_audit/TIMING_LOCK`!
   - On frozen `trackB_external_tbm/independent_nw_top20.json` (`47 × 20 = 940` fixed candidates): produce **`bundles_post22/ablation_nw20_usalign_nworder`** & **`bundles_post22/ablation_nw20_usalign_rerank`** (realigning those exact 940 pairs using `USalign -mol RNA -atom " C1'"` with P0's `shared_v05_query_c1`, keeping NW order AND US-align score order!).
2. **P1-B2 (`val39_cut2021` `39 × 4,966` & `val39_prior` `39 × 7,925` External TBM Suite)**:
   - Run on BOTH `val39_cut2021` (`34` subpools, `54,730` legal pairs) and `val39_prior` (`36` subpools, `86,027` legal pairs) using exact `legal_rows_val39_{cut2021,prior}.json` and emitting standardized bundles under `bundles_val39_cut2021/` and `bundles_val39_prior/`:
     - **`ext_nw_fullpool`** (`unified_3bead`)
     - **`ext_kaggle_sol2`** (`unified_3bead` Top-4 + `native_c1` Top-5)
     - **`ext_rnapro_sol1`** (`unified_3bead` Top-4 + `native_c1` Top-5 — log every 16-bit `parasail` saturation event since `val39` reaches `730 nt`!)
     - **`ext_blastn_local`** & **`ext_blastn_nw`** (physical `makeblastdb` sub-indexes per `legal_rows_sha256`, 100% dump verified)
     - **`ext_mmseqs2_local`** & **`ext_mmseqs2_nw`** (stop-loss ≤20 min per pool)
     - **`ext_nhmmer_local`** & **`ext_nhmmer_nw`** (stop-loss ≤20 min per pool)
     - **`ext_rfam_cm_only`** & **`ext_rfam_cm_nw_fallback`**: on `val39_cut2021` **immediately reuse P0 Track B's verified offline `4,966`-template Rfam scan** (ZERO rescanning needed!). On `val39_prior`, scan ONLY the `2,959` delta templates (`7,925 - 4,966`, stop-loss ≤35 min; if exceeded, document and deliver `val39_cut2021` Rfam cleanly!).
     - **`ext_usalign_val39_cut2021`** & **`ext_usalign_val39_prior`** (reusing P0's verified `USalign` binary & `4,966` template PDBs + dumping delta `2,959` PDBs, consuming Track A's `shared_v05_val39_c1/`): run a 3-query (short/med/long) 4w `-dir2` pilot first! If projected full pool is `≤30 min`, run full legal pool; if `>30 min`, run on `val39` Top-128 screened candidates (or NW Top-128) and label transparently (30-min stop-loss per pool!).
   - Under `p1_audit/TIMING_LOCK`, run 4w (and 1w where fast) cold (3×) + warm (1+3×) timing for all methods on `val39_cut2021` & `val39_prior`, recording batch wall time and single-query P50/P95 (`timings_p1_trackB.jsonl`, `timing_summary_p1.json`, `offline_build_p1_trackB.json`).
3. **Deliverables**: All bundles (`bundles_post22/`, `bundles_val39_cut2021/`, `bundles_val39_prior/`), `timings_p1_trackB.jsonl`, `timing_summary_p1.json`, `offline_build_p1_trackB.json`, `locks_p1_trackB.jsonl`, `P1_TRACKB_SUMMARY.md`, `REPRODUCE.md`, and self-verified `SHA256SUMS`.
