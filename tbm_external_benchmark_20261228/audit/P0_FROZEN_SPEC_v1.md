# P0 Frozen Specification: Head-to-Head Accuracy & Speed Benchmark of Our RNA-TBM vs External Template-Based Methods (`POST22_47 × 4,966`)

**Date**: 2026-12-28  
**Governance**: 3-Party Converged (`AGY × Codex #1 × Codex #2`), User Approved (`批准 分工给codex分别干活`)  
**Workspace Root**: `/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_tbm_benchmark_20261228/`

---

## 0. Hard Compliance & Anti-Leakage Rules (Zero Tolerance)

1. **Strict Ground-Truth Isolation**:
   - **ONLY AGY** may open `audit/post22_47_gt_sealed.pkl` (chmod `0600`).
   - **Codex #1 (Track A)** and **Codex #2 (Track B)** MUST NEVER open `post22_47_gt_sealed.pkl`, `work_tbm_upperbound_20261225/shared_corpus_post22_47/post22_47_queries.pkl`, `track_T5*/evaluation/`, `track_T5*/t5*_post22*`, `test_post2021_primary_SEALED.parquet`, or any `2025H2`/`2026` lockbox!
   - All upstream directories (`work_tbm_upperbound_20261225/`, `work_ultra_rna_template_20261228/`, `work_rna_tpl_m2_20261225/`, `/inspire/ssd/project/sais-bio/public/xiangwenkai/`) are **100% READ-ONLY**.
2. **Banned Models / Weights**:
   - **NO `Protenix v1.0.0`**, **NO `RNAPro` neural checkpoints**, **NO `Boltz`** or any post-2021 structural DL checkpoint. Tier G strictly uses **`Protenix v0.5.0` (`<=2021-09-30`) ONLY**.
3. **Exclusive Write Scopes**:
   - `audit/` — AGY sole writer
   - `trackA_ours_and_3d/` — Codex #1 sole writer (GPU 0, CPU `32-47,96-111`)
   - `trackB_external_tbm/` — Codex #2 sole writer (CPU ONLY `CUDA_VISIBLE_DEVICES=""`, CPU `48-63,112-127`)
4. **Exclusive `TIMING_LOCK` & Resource Ceiling**:
   - Every official timing run (and heavy benchmark/compilation sweep) MUST hold `audit/shared_eval_contract.py::timing_lock(...)` on `audit/TIMING_LOCK` in the parent process until ALL child processes exit, logging to `locks_trackA.jsonl` or `locks_trackB.jsonl`.
   - Ceiling per track: `≤4` compute workers, `≤6` total process-tree threads, `≤64 GiB` RSS, single-threaded BLAS (`OMP/OPENBLAS/MKL/NUMEXPR/BLIS_NUM_THREADS=1`), GPU 0 `≤18 GiB` VRAM (Track A only).
   - **Exact-Digest Accuracy↔Speed Binding**: Every `(Accuracy, Speed)` point on the Pareto frontier MUST come from the **same executable, template snapshot, panel, and verified bundle output digest**. Never attach `ultra-rtbm 0.4.0` `dev60` speeds to `POST22_47` accuracy!

---

## 1. Frozen Common Panel & Shared Reconstruction Contract

- **Primary Panel**: `POST22_47` (`47` queries, `2021-12-29..2024-09-04`, lengths `12..146 nt`) × `4,966` `<=2021-09-30` templates (`1978-05-17..2021-09-29`, `2,362` unique sequences, **0 PDB overlap** across all 4 layers via `T5b`).
- **Frozen Inputs** (verified via `audit/P0_FROZEN_INPUTS.sha256` before execution):
  - `audit/frozen_inputs/post22_47_blind_queries.{json,fa}` (label-free queries, ZERO coordinates)
  - `audit/frozen_inputs/templates_le2021_4966.{pkl,fa,_meta.json}` (exact `0..4965` row ordering)
  - `audit/frozen_inputs/legal_rows_by_query.json` (`32` unique `legal_rows_sha256` sub-pools, `76,417` total legal pairs under `release_date <= 2021-09-30`, `release_date < query_date`, `pdb != query_pdb`, `c1_cov >= 0.5`, `L_q/2 <= L_t <= 2*L_q`)
  - `audit/frozen_inputs/dev6_sanity_queries.json` (`6` non-evaluation dev queries `28..758 nt`) & `negative_fixtures.json`
- **Shared Contract (`audit/shared_eval_contract.py`)**:
  - Strict monotonic alignment validation (`validate_mapping`).
  - **Valid Hit Rule**: `n_direct_c1 >= 3` BEFORE compact gap/tail filling (`reconstruct_3bead_unified`). If `<3` direct C1', `valid_hit=False`, `pred=None` (NO synthetic A-form false hits!).
  - **Dual Views**:
    - `unified_3bead` (Primary): raw monotonic mapping → `reconstruct_3bead_unified` → PDB + full-sequence UID deduplicated Top-4 slots (missing slots stay empty `valid_hit=False`; never silently promote Rank-2 to Rank-1!).
    - `native_c1` (Appendix for `sol1`/`sol2`): native single-point `C1'` `(L, 3)` validated by `validate_native_c1` (fixed `PYTHONHASHSEED` & RNG, NEVER duplicated to 3-bead; record `is_synthetic_fill` & noise flags!).
  - **AGY Primary Endpoint & Stats** (run strictly by AGY after both tracks seal):
    - Primary: **All-`N` (`n=47`) equal-weight Rank-1 fixed-correspondence `C1'` TM-score** (empty/fail/timeout = `0.0`), primary pre-registered contrasts `ours_seqonly_fresh_online` vs `ext_rnapro_sol1` & `ext_kaggle_sol2` (10,000-resample PDB-cluster paired bootstrap 95% CI + Holm correction).
    - Co-reported: Hit Rate (`≥3` direct C1' & `≥70%` cov), All-`N` lDDT & direct `C1'` cov, conditional RMSD (`n_hit/N`) + pairwise common-success RMSD + All-`N` RMSD `≤5/10/15/20 Å` success rates, Best@4, deployed NW-fallback rows, `US-align -TMscore 1 -mol RNA -atom " C1'"` independent audit, and stratified breakdowns (`n=42` non-exact-seq, `29` single-chain, `17` strictly novel single-chain, `18` multichain).

---

## 2. Track A Scope (`Codex #1` · `trackA_ours_and_3d/` · GPU 0 + CPU `32-47,96-111`)

1. **P0a Sanity & Shared `v0.5.0` Export (Do First so Track B Can Run `US-align`!)**:
   - Verify `P0_FROZEN_INPUTS.sha256` PASS + pass negative/dev6 sanity tests (`sanity_trackA.json`).
   - Export the 47 blind `Protenix v0.5.0` Rank-1 predicted query `C1'` & 3-bead coordinates (selected purely by blind `ranking_score` from frozen `work_tbm_upperbound_20261225/track_T5_post22_external_eval/protenix_v05_post22_preds`, NO GT!) into `trackA_ours_and_3d/shared_v05_query_c1/` (`.pdb` files with exact residue numbering `1..L` and atom `" C1'"` + `v05_query_c1_manifest.json` with SHA-256), plus bundle `protenix_v05_direct` (`view="direct_3d"`). Also export the exact `6,016` screened candidate pair list (`screen6016_pairs.json`) from frozen `T5` (no GT!) so Track B's `US-align` pilot runs on the **exact same 6,016 pairs**!
2. **Tier F Primary: Standalone Zero-3D Pure TBM (`ours_seqonly_archived_replay` & `ours_seqonly_fresh_online`)**:
   - Build clean standalone runner strictly banning any read of `fold`/3D/Protenix files (enforce via Python `sys.addaudithook`!).
   - Produce **`ours_seqonly_archived_replay`** (replaying frozen upstream features through frozen `T5b` pre-2021 `grid_branch` weights to verify exact match to historical `SeqOnly_PairRidge`).
   - Produce **`ours_seqonly_fresh_online`** (PRIMARY): from `post22_47_blind_queries.json` ONLY, compute fresh online **query `RiNALMo-Giga` (GPU 0) + query `Rfam` (`cmscan+cmalign`) + query `TS14k/RNAfold` 2D prior + candidate scoring/PairC2F/medoid/rerank + `reconstruct_3bead_unified`**. Compare output digests vs `archived_replay` and report any float drift transparently!
   - Under `TIMING_LOCK`, measure **offline template-bank ledger** (`offline_build_trackA.json`) AND **online cold (3× fresh interpreter) + warm (1 warmup + 3–5×, zero query caching)** for `ours_seqonly_fresh_online` (with full stage breakdown: `RiNALMo`, `Rfam`, `2D_prior`, `search_pairc2f_rerank`, `reconstruct_io`; both 1w & 4w CPU downstream + GPU 0, plus single-query P50/P95).
3. **Tier G: Predicted-3D-Assisted TBM (`ours_t5b_reranker_3d`, `ours_dualgeom_only_3d`, & Bonus `ours_search3d_gpu_fullpool`)**:
   - Standalone blind replay of `T5b grid_branch.Reranker` (`ours_t5b_reranker_3d`, Top-4 `unified_3bead`) and standalone `DualGeom` branch (`ours_dualgeom_only_3d`) using ONLY `shared_v05_query_c1` + frozen `T5b` weights.
   - **Fresh `Protenix v0.5.0` Online Timing**: Run **at least 1 complete fresh end-to-end 47-query `Protenix v0.5.0` pass** (5 samples, seed 20261225, 4 recycles, 200 steps — matching `T5/predict3d.py`) under `TIMING_LOCK` on GPU 0 (expected ~9–10 min!) to record exact measured cold/warm per-query P50/P95 and total wall clock (do NOT extrapolate from old logs!).
   - **Bonus Full-Pool `search3d` (`ours_search3d_gpu_fullpool`, stop-loss ≤30 min)**: Run our audited Phase 2/3 GPU 0 `librigid_gpu.so` (`P=4×I=3`) on the **exact 47 `shared_v05_query_c1` queries × all `76,417` legal pairs** (all 47 queries are `≤146 nt`; explicitly log & handle any legal template `>768 nt` — zero silent drops!), measuring both accuracy bundle and `TIMING_LOCK` cold/warm speed!
4. **Deliverables**: All bundles (`write_method_bundle`), `timings_trackA.jsonl`, `offline_build_trackA.json`, `locks_trackA.jsonl`, `TRACKA_SUMMARY.md`, `REPRODUCE.md`, and self-verified `SHA256SUMS`.

---

## 3. Track B Scope (`Codex #2` · `trackB_external_tbm/` · CPU ONLY `48-63,112-127`)

1. **P0a Sanity, Leakage Gate & `US-align` Build (30-min stop-loss on `US-align`)**:
   - Verify `P0_FROZEN_INPUTS.sha256` PASS + pass negative/dev6 sanity tests (`sanity_trackB.json`).
   - Clone pinned `https://github.com/pylelab/USalign` into `trackB_external_tbm/third_party/USalign/`, record commit SHA, build flags, license notice, compile `USalign`, and verify fixtures explicitly with **`-mol RNA -atom " C1'"`** (identical, 1-nt shift, interior deletion, missing C1', short chain, `-TMscore 1`, and `-dir2` batch mode!). Save compiled binary path & SHA-256 in `usalign_meta.json` (AGY will also reuse this verified binary for independent `-TMscore 1` audit!). If >30 min fails, log & proceed without blocking Tier S/F!
2. **Tier S External Pure Sequence / Homology TBM Baselines** (`POST22_47 × 4,966` exact per-query legal pools):
   - **`ext_nw_fullpool`** (`unified_3bead`): Independent full-pool affine NW (`+2/-1.5/-8/-0.4`, norm `L_q + L_t`, `N:N` mismatch, exact tie-break by `row_id`, PDB+UID dedup, Top-4). Also export `independent_nw_top20.json` (locked Top-20 per query for shared-candidate alignment ablation!).
   - **`ext_kaggle_sol2`** (`unified_3bead` Top-4 AND `native_c1` Top-5): Whitelist-extracted pure logic from `RNAPro/preprocess/template_generation_sol2.py` (NO top-level CSV I/O! `Bio.Align.PairwiseAligner` `+2/-1.5/-8/-0.4`, `len_ratio ≤ 0.3`, norm `2*min`, fixed RNG/hash seeds, explicit `is_synthetic_fill` flags).
   - **`ext_rnapro_sol1`** (`unified_3bead` Top-4 AND `native_c1` Top-5): Whitelist-extracted pure logic from `RNAPro/preprocess/utils.py` via `rnapro/bin/python` (`parasail 1.3.4`, multi-tier length filter, RNA features built ONLY from frozen `4,966` templates inside `trackB_external_tbm/`, `≥80th` pct `≤50`, `KMeans(K=5, seed=42)` kept at `K=5` before reading Top-1/Top-4!). Log `saturated` flag on every call; record exact noise & de-novo fill flags.
   - **`ext_blastn_local` & `ext_blastn_nw`** (`unified_3bead`): `blastn 2.17.0+` (`blastn-short` for `<30 nt`, `blastn` otherwise, `-strand plus`, pinned E-value/dust/max_target_seqs, U→T lossless index mapping) using **32 physical `makeblastdb` sub-indexes** keyed by exact `legal_rows_sha256` (verify 100% ID/seq dump!). Best collinear HSP per template; emit BOTH local HSP mapping (`ext_blastn_local`) AND global NW realignment (`ext_blastn_nw`), preserving all empty hits cleanly!
   - **`ext_mmseqs2_local` & `ext_mmseqs2_nw`** (`unified_3bead`, stop-loss ≤20 min): `mmseqs 13-45111+ds-2` (`--search-type 3`, same 32 legal sub-indexes, plus strand) local HSP + NW realignment!
3. **Tier F External Family-Mediated Pure TBM**:
   - **`ext_rfam_cm_only` & `ext_rfam_cm_nw_fallback`** (`unified_3bead`): `cmscan 1.1.5` + `cmalign` (`Rfam.cm` pinned SHA-256, `--cpu 0 --noali --rfam --cut_ga --toponly`, plus strand). Offline scan/align of `4,966` templates; online scan/align of `47` queries; strictly monotonic same-family consensus-column mapping (no forced insertion pairing). Emit BOTH pure family-only (`ext_rfam_cm_only`) AND deployed NW-fallback (`ext_rfam_cm_nw_fallback`, charging fallback time explicitly!).
4. **Tier G External Gold-Standard `US-align` 3D Search** (if `US-align` P0a passed):
   - Dump clean C1' PDBs for the `4,966` templates (`offline_build_trackB.json`).
   - Consume Track A's `trackA_ours_and_3d/shared_v05_query_c1/` (verified by SHA-256!) and run `USalign -mol RNA -atom " C1'" -dir2`:
     - **`ext_usalign_screen6016`** (`unified_3bead`): on Track A's exact `6,016` screened pairs (`screen6016_pairs.json`).
     - **`ext_usalign_fullpool`** (`unified_3bead`, conditional on ≤30 min extrapolation): benchmark 1 representative short/med/long query against all legal templates with 4w `-dir2`; if projected total for all 47 queries (`76,417` pairs) is `≤30 min`, run full legal pool! Otherwise document exact extrapolation and deliver `ext_usalign_screen6016`.
5. **Exclusive Paired Timing (`TIMING_LOCK`)**:
   - Record all offline build times (`offline_build_trackB.json`).
   - Under `TIMING_LOCK`, run cold (3× fresh interpreter) + warm (1 warmup + 5× balanced order, zero query caching) at **1w AND 4w** (where parallelizable) for all Tier S/F baselines (+ `US-align` batch), recording batch wall time AND single-query P50/P95!
6. **Deliverables**: All bundles (`write_method_bundle`), `independent_nw_top20.json`, `usalign_meta.json`, `timings_trackB.jsonl`, `offline_build_trackB.json`, `locks_trackB.jsonl`, `TRACKB_SUMMARY.md`, `REPRODUCE.md`, and self-verified `SHA256SUMS`.
