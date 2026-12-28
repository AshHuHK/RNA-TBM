# Unanchored Discussion Brief: Head-to-Head Accuracy & Speed Benchmarking of Our RNA-TBM vs External Template-Based Methods

**Date**: 2026-12-28  
**Mode**: Anti-Anchoring Round 1 (Independent Analysis Only — NO heavy compute, NO code implementation, NO reading the peer's Round 1 memo!)  
**Peer Isolation**:
- Codex #1 writes ONLY to `tbm_benchmark_discussion/round1_bench_codex1.md` (MUST NOT read `round1_bench_codex2.md`).
- Codex #2 writes ONLY to `tbm_benchmark_discussion/round1_bench_codex2.md` (MUST NOT read `round1_bench_codex1.md`).

---

## 1. User Request & Honest Current Gap

The user asked:
> **"有评估我们的tbm和别的模版based 的方法在精度速度上比吗 和codex讨论如何进行"**

### Factual Inventory of What Already Exists vs What Is Missing
1. **Existing Accuracy Evaluations (`work_tbm_upperbound_20261225/`)**:
   - `T3 (Aligner-Omni)` on `val39` (`n=39`, 35 PDBs, `2025-06-04..2026-03-18`, `7,925` templates): Rank-1 **`14.00 Å`** (median `9.23 Å`, mapped-only `12.22 Å`, `TM 0.345 / lDDT 0.502`), Best@4 **`11.73 Å`**.
   - `T5b (strict <=2021-09-30 4-layer zero-PDB-exposure refit)` on `POST22_47` (`n=47`, `2021-12-29..2024-09-04`, `4,966` templates): Rank-1 **`8.18 Å`** / Best@4 **`6.99 Å`** (`SINGLE_CHAIN_29`: `6.82 / 5.86 Å`; `SC_STRICTLY_NOVEL_17`: `8.13 / 6.85 Å`); `val39 cut2021`: `17.93 / 16.51 Å`.
   - **What it was compared against**: ONLY same-pool 1D affine NW (`A_NW`, `+2/-1.5/-8/-0.4`), our own historical `v9.6.1 PlanB_neff` (Obsidian Vault), and non-TBM end-to-end `Protenix v0.5.0`.
   - **Missing**: Systematic head-to-head **accuracy** comparison against external template-based RNA modeling / retrieval / alignment pipelines on the exact same time-safe pools.
2. **Existing Speed Evaluations (`work_ultra_rna_template_20261228/`, Phases 1–4, `ultra-rtbm 0.4.0`)**:
   - Benchmarked `ultra-rtbm 0.4.0` (4w `full_evidence` `~5.11 s`/60 queries [`85 ms`/query], `std_only` `~1.43 s`/60 queries [`24 ms`/query], `Rfam` 4w dynamic `13.90 s`/240 queries [`58 ms`/query], GPU `search3d` `147.9 ms`/12×8,199 [`12.3 ms`/query], explicit GPU `cuda-exact` `4.42 s`/60 queries & P95 `-57.9%`) ONLY against our **own unaccelerated Python/static baselines** on `Stage M2` `dev60`/`dev240` (`7,695` pool rows).
   - **Missing**: Systematic head-to-head **end-to-end accuracy + speed (Pareto frontier)** comparison against external TBM pipelines, including full accounting of query-side upstream feature/prior compute (`RiNALMo`, `Rfam`, `TS14k/RNAfold`, and `Protenix v0.5.0` when 3D-assisted).

---

## 2. Verified Local Assets & Candidate External TBM Baselines (Read-Only Upstream)

### 2.1 Frozen Zero-Leakage Benchmarks (Never Touch `test_post2021_primary_SEALED.parquet` or `2025H2`/`2026` Lockboxes!)
- **Panel 1 (`POST22_47` × `<=2021-09-30` 4,966 templates)**: `work_tbm_upperbound_20261225/shared_corpus_post22_47/post22_47_queries.pkl` (`n=47`: `29` single-chain, `17` strictly novel single-chain, `18` multichain; 4-layer 0 PDB exposure via `T5b`).
- **Panel 2 (`val39` × `7,925` templates per-query `prior` AND `4,966` `<=2021-09-30` `cut2021`)**: `work_tbm_upperbound_20261225/shared_corpus/{val_queries_39.pkl, train_templates.pkl, v961_reference_39.json}` (`n=39`, `35` PDBs, `0` PDB overlap).
- **Panel 3 (Speed reference `Stage M2` `dev60` / `dev240` × `7,695` templates)**: already pinned in `PHASE3_FROZEN_MANIFEST.json`.

### 2.2 External TBM Pipelines & Bioinformatics Tools Verified on This Server (Read-Only)
1. **`RNAPro` TBM-sol1 (NVIDIA / Kaggle Stanford RNA 3D Folding)**:
   - Path: `/inspire/ssd/project/sais-bio/public/xiangwenkai/GITHUB/RNAPro/preprocess/{template_generation.py, utils.py}`
   - Dependencies verified in `/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/rnapro/bin/python`: `parasail 1.3.4`, `Bio 1.85`, `scipy 1.17.0`, `sklearn`.
   - Method: multi-tier length filtering + `parasail`/composite similarity + RNA structural/composition features + KMeans diversity + coordinate transfer.
2. **Kaggle Stanford RNA 3D Folding Part 2 — 2nd Place Pure-TBM (`sol2`)**:
   - Path: `/inspire/ssd/project/sais-bio/public/xiangwenkai/GITHUB/RNAPro/preprocess/template_generation_sol2.py`
   - Method: Biopython `PairwiseAligner` (`+2 / -1.5 / -8 / -0.4`) + `len_ratio ≤ 0.3` + vectorized segment transfer + gap interpolation.
3. **Classic Kaggle Pure-TBM Notebook / Variants on Disk**:
   - Path: `/inspire/ssd/project/sais-bio/public/xiangwenkai/project/{TBM_solution.py, TBM_solution3.py, TBM_solution_simple.py, TBM_solution_simple_BGSU.py, rna_3d_folds_tbm_only_approach.py}` (`Bio.pairwise2` / `Bio.Align` + k-mer/distance).
4. **Standard Bioinformatics Homology / Profile / Secondary-Structure Aligners Installed Locally**:
   - `blastn` & `makeblastdb` (`RF2NA/bin`, `rMSA/bin`)
   - `mmseqs` (`group_sync_20261222_4090/work_codex2/route1_stage1a/mmseqs`)
   - `nhmmer` / `nhmmscan` (`RF2NA/bin`)
   - `cmscan` / `cmalign` / `cmfetch` / `cmsearch` (`RF2NA/bin`, Infernal + Rfam 4,178 CMs — pure Rfam family-mediated TBM without RiNALMo/PairC2F/DualGeom)
   - `mafft` / `mafft-qinsi` / `mafft-xinsi` (`RF2NA/bin` — RNA secondary-structure-aware alignment)
   - `RNAfold`, `RNAplfold`, `RNAforester`, `RNApaln`, `RNApdist` (`anaconda3/envs/vfold/bin/`, `rMSA/bin`), `cd-hit-est-2d` (`RF2NA/bin`, `rMSA/bin`)
5. **Candidate External Open-Source Tools NOT Currently Installed (GitHub/Internet Is Reachable — Should We Add Any or Skip?)**:
   - **`US-align` / `RNA-align`** (Zhang Lab single-file C++): both for standardized 3D TM-score evaluation AND as an external **3D structural template search baseline** (e.g., querying predicted `Protenix v0.5.0` 3D coords against all `4,966`/`7,925` templates — direct head-to-head vs `ultra-tbm search3d`!).
   - **`LocARNA` / `Foldalign`**: Sankoff-style sequence + 2D base-pair alignment (classic 2D-TBM aligner vs our `PairC2F`).
   - **`ModeRNA`**: classic comparative RNA 3D full-atom modeler (legacy Python/dependency risk vs coordinate transfer).
   - **Hard Rule Reminder**: `Protenix v1.0.0` is strictly BANNED on PDB benchmarks (`v0.5.0` ONLY, `<=2021-09-30`); similarly, external DL weights trained on post-2021 PDBs (`RNAPro` checkpoints, `Boltz`, etc.) MUST NOT be conflated with zero-leakage post-2021 pure TBM accuracy claims.

---

## 3. Six Open Design Questions for Your Independent Analysis

Please inspect relevant local files (`work_tbm_upperbound_20261225/`, `RNAPro/preprocess/{utils.py, template_generation_sol2.py}`, `work_ultra_rna_template_20261228/`, installed binary versions) as needed, and give your **independent, blunt, quantitatively grounded** recommendations on:

1. **Q1 — Competitor Matrix & Fair Tiering**:
   - Which exact external TBM baselines should be included (and which excluded as redundant/unfair/obsolete) so reviewers see a credible, non-strawman comparison across:
     - (a) Pure sequence/homology TBM,
     - (b) Family / 2D-structure-aware pure TBM (zero 3D folding model),
     - (c) Predicted-3D-assisted / folding-space TBM (where our `DualGeom` & `ultra-tbm search3d` live)?
   - Should we check `RNAPro/preprocess/utils.py` (`sol1`) and `template_generation_sol2.py` (`sol2`) closely for hidden bugs, data-leakage assumptions, or runtime pitfalls before adapting them to our frozen pools?

2. **Q2 — Controlling Confounders (Pool, Temporal Cutoff, Zero-Hit Queries, Coordinate Transfer)**:
   - How do we guarantee **100% identical template pools & per-query temporal cutoffs** across every competitor (especially `BLASTN`/`MMseqs2`/`nhmmer` index construction vs per-query `prior` date filtering on `val39` vs fixed `<=2021-09-30` pool on `POST22_47` & `val39 cut2021`)?
   - How should we decouple **retrieval + alignment accuracy** from **gap/tail coordinate reconstruction** (e.g., native tool coordinate transfer vs standardized `coords_from_alignment_compact` replay)?
   - How should **zero-hit / partial-coverage queries** (very common for `BLASTN`, `MMseqs2`, `nhmmer`, `Rfam-only` on novel RNAs!) be scored without distorting mean/median RMSD or TM-score?

3. **Q3 — Brutally Honest End-to-End Speed & Pareto Accounting**:
   - What is the EXACT fair wall-clock definition so our speed claims cannot be attacked as "hiding upstream cost"?
   - Specifically, dissect:
     - One-time offline database indexing (`makeblastdb`, `mmseqs createdb`, our `mmap` + template bank) vs per-query online runtime;
     - Our **two deployable operating points**:
       - **Pure-TBM (no 3D folding model)**: `RiNALMo-Giga` query embedding + `Rfam` (`ultra-tbm rfam` dynamic 4w) + `TS14k/RNAfold` 2D prior + `ultra-rtbm` exact search/pack (note: verify whether `T3`/`T5b` code actually uses `ultra-rtbm` accelerated kernels yet, OR whether there is a gap between `T3/T5b` Python code and `Stage M2` `ultra-rtbm 0.4.0`!);
       - **3D-Assisted TBM**: `Protenix v0.5.0` query 3D prediction + `ultra-tbm search3d` (`~12 ms`/query) vs `Protenix v0.5.0` + `US-align` (full-pool 3D search)!
   - What CPU/GPU hardware normalization (same cores, same worker count, cold vs warm, `TIMING_LOCK`) is required so speed ratios are apples-to-apples?

4. **Q4 — Bridging the `T3/T5b` (`val39`/`POST22_47`) vs `Stage M2 / ultra-rtbm` (`dev60`/`dev240`) Gap**:
   - Notice that `ultra-rtbm 0.4.0` currently wraps the **Stage M2** template pipeline (`7,695` pool, `dev60`/`dev240`), whereas `T3`/`T5b` accuracy was measured on `val39` (`7,925` pool) and `POST22_47` (`4,966` pool).
   - How should we evaluate **BOTH accuracy AND accelerated speed on the SAME benchmark panel(s)** without breaking any frozen Phase 1–4 manifests or introducing subtle drift?

5. **Q5 — Should We Compile/Install Any Missing External Tool (e.g. `US-align`, `LocARNA`, `ModeRNA`)?**
   - Assess cost/benefit, reproducibility, and licensing/dependency risk for each. In particular, is compiling single-file `US-align` C++ a high-leverage win (gives us both an independent standard TM-score judge AND a gold-standard external 3D-TBM search speed/accuracy competitor vs `ultra-tbm search3d`)?

6. **Q6 — Proposed Execution Roadmap, Dual-Track Division & Stop-Loss Gates**:
   - Propose a concrete, staged execution plan (P0 must-have vs P1 nice-to-have), clean **Track A (Codex #1, GPU 0 + CPU)** vs **Track B (Codex #2, CPU / GPU 1)** ownership, exact acceptance/audit checks, and realistic wall-time budget.

---

## 4. Expected Output Format

Write a concise, evidence-backed memo (`≤ 250` lines) to your designated `round1_bench_codex*.md` file, citing exact verified file paths/code facts you checked, highlighting any hidden traps/failure modes you found, and concluding with a crisp proposed baseline table + P0/P1 roadmap.
