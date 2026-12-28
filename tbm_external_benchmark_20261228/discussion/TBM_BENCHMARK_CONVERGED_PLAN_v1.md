# 3-Party Converged Plan: Head-to-Head Accuracy & Speed Benchmark of Our RNA-TBM vs External Template-Based Methods

**Date**: 2026-12-28  
**Convergence**: `AGY × Codex #1 (round1_bench_codex1.md, SHA 872b8c38...) × Codex #2 (round1_bench_codex2.md, SHA d67404e4...)` — Independent Round 1 memos achieved near-100% convergence on scientific framing, pitfalls, metrics, and P0/P1 execution order.  
**Status**: **DESIGN CONVERGED — AWAITING USER APPROVAL TO LAUNCH P0** (No benchmark runs or external installs executed yet).

---

## 1. Honest Current Status & Four Critical Baseline Corrections

We do **NOT** yet have an apples-to-apples head-to-head accuracy + end-to-end speed table against external RNA-TBM pipelines. Furthermore, independent code audits by Codex #1 & Codex #2 exposed **four critical pitfalls** we MUST enforce so reviewers cannot tear down the benchmark:

1. **Separate Zero-3D Pure TBM from Predicted-3D-Assisted TBM**:
   - Historical `val39` **`14.00 Å`** (`T3` pre-mosaic 20; pre-locked 40 w/ mosaic = `14.89 Å`) and `POST22_47` **`8.18 Å`** (`T5b` early grid 20) **BOTH consume predicted 3D coordinates (`Protenix v0.5.0`, 5 samples)** via dual-channel geometry recall & reranking!
   - Our true **Zero-3D Pure TBM (`T5b grid_branch.SeqOnly_PairRidge`)** sits at **`9.3254 / 8.0662 Å`** (Rank-1 TM `0.3097`, lDDT `0.6098`) on `POST22_47` and **`19.6607 / 18.0052 Å`** on `val39 cut2021` (`17.1089 / 14.1898 Å` on `val39 prior` 40). It must be isolated into a standalone runner that strictly forbids reading any `fold`/3D files.
2. **Historical `A_NW` (`11.44 Å`) Is NOT Independent Full-Pool NW**:
   - In `T5b/evalb.py`, `A_NW` scored the shared `dual` candidate list (which already benefited from mixed/3D recall). We must run a truly **independent full-pool affine NW** (`+2/-1.5/-8/-0.4`) as our sequence baseline.
3. **Never Splice `ultra-rtbm 0.4.0` Speeds onto Historical `T3/T5b` Accuracy**:
   - `ultra-rtbm 0.4.0` (`5.11 s`/60 `B2`, `1.43 s`/60 `C2`, `147.9 ms` `search3d`) is pinned to `Stage M2` `dev60` (`7,695` pool, precomputed priors, `P=4×I=3` `len≤768`), whereas `T3/T5b` ran on `val39`/`POST22_47` with `Protenix v0.5.0` taking **`~11.3–11.6 s`/query** on `POST22_47` and **`~16.9 s`/query** on `val39`. Every `(Accuracy, Speed)` point on our Pareto frontier must come from the **exact same executable, template snapshot, panel, and verified output digest**.
4. **External Kaggle/RNAPro Script Traps (`sol1` & `sol2`) & Local Binary Reality**:
   - `RNAPro/preprocess/template_generation.py` (`sol1`) and `template_generation_sol2.py` (`sol2`) execute top-level CSV reads/cache writes on import — must whitelist-extract pure functions into isolated adapters, never import entrypoints or reuse Kaggle caches.
   - `sol1` uses 16-bit `parasail` (log `saturated` flag), keeps `≥80th` percentile (`≤50` candidates), clusters with `KMeans(K=5)` (keep `K=5` intact before taking Top-1/Top-4!), adds noise even to Rank-1, and outputs **single-point `C1'`**. `sol2` fills missing slots with straight lines and also outputs **single-point `C1'`**. Never duplicate `C1'` into 3-bead!
   - `coords_from_alignment_compact` marks any finite coord mapped and still synthesizes an A-form chain with 0 anchors — must enforce **`≥3 direct C1'` anchors** to count as a valid template hit.
   - Local tool checks: `BLAST+ 2.17.0+`, `Infernal 1.1.5`, `MMseqs2 13-45111+ds-2`, `rnapro/bin/nhmmer 3.4` (`RF2NA/bin/nhmmer` missing `libgsl.so.25`), `rnapro` Python (`parasail 1.3.4`, `Bio 1.85`, `sklearn 1.7.1`), `vienna/bin/RNAfold 2.7.2` work; `MAFFT Q-INS-i / X-INS-i` lacks `mxscarnamod` (skip in P0); `US-align` is not yet compiled (single-file C++ + headers from pinned GitHub commit, MUST pass `-mol RNA -atom " C1'"` since default RNA atom is `C3'`!).

---

## 2. Converged Three-Tier Competitor Matrix (P0 vs P1)

All methods share the **exact same per-query legal template pool** (`release_date < query_date`, `pdb != query_pdb`, `C1' cov ≥ 50%`, `[L/2, 2L]` common entry pool; P0 primary panel = **`POST22_47 × 4,966` fixed `<=2021-09-30` templates**, zero PDB overlap across all 4 layers; transparently report `n=42` non-exact-seq, `29` single-chain, `17` strictly novel single-chain, `18` multichain strata + `Rfam`/`RiNALMo` upstream date caveats).

| Information Tier | P0 Must-Have (`POST22_47 × 4,966`) | P1 Extensions (`val39` + Extra Tools) | Scientific Question Answered |
|---|---|---|---|
| **Tier S: Pure Sequence / Homology TBM** (CPU only, zero NN/2D/3D) | 1. **Independent Full-Pool Affine NW** (`+2/-1.5/-8/-0.4`)<br>2. **Kaggle 2nd-Place Pure-TBM (`sol2` adapted)** (`Bio.Align` + `len_ratio≤0.3`)<br>3. **`RNAPro` TBM-sol1 (`sol1` adapted)** (`parasail` + RNA feats + `KMeans(5)`)<br>4. **BLASTN-TBM** (`blastn` / `<30 nt` `blastn-short`, local HSP + `BLASTN→NW` row) | • `MMseqs2` (`--search-type 3`) or `nhmmer 3.4` (`rnapro/bin`) | How fast & accurate are standard sequence/homology & Kaggle TBM pipelines on the exact same time-safe pool? |
| **Tier F: Family / 2D-Aware Pure TBM** (Zero Predicted 3D!) | 5. **Infernal/Rfam CM-TBM** (`cmscan + cmalign` monotonic consensus cols; pure family-only + `Rfam→NW` deployed fallback)<br>6. **Ours: Independent `SeqOnly_PairRidge` (`T5b` zero-3D)** (strictly forbids reading any 3D file; archived-feature replay + fresh online query `RiNALMo` + `Rfam` + `TS14k/RNAfold` + search/pack) | • `LocARNA` on shared independent-NW Top-20 (`47×20=940` pairs)<br>• Port bit-exact `ultra-rtbm 0.4.0` accelerated kernels onto `SeqOnly` & re-verify 0 bit diff | Without ANY 3D folding model, how much accuracy do RNA-FM + Rfam + 2D PairC2F add over Tier S / Rfam-only, and at what true end-to-end latency? |
| **Tier G: Predicted-3D-Assisted TBM** (Same `Protenix v0.5.0` Query 3D!) | 7. **Ours: `T5b` `Reranker` (`Seq + DualGeom`)** + standalone `DualGeom` branch<br>8. **External Gold-Standard `US-align` 3D Search** (`-mol RNA -atom " C1'"`, `-dir2` batch mode, fed the **exact same `Protenix v0.5.0` Rank-1 query**) on shared `6,016` screened pairs (P0 pilot)<br>9. *(Non-TBM context)*: Native `Protenix v0.5.0` Rank-1 (`8.74 Å`) | • Full-pool `US-align` vs `ultra-tbm search3d` (`47×4,966`, handling `len>768` transparently)<br>• Full `val39 cut2021` & `val39 prior` reproduction<br>• *(Deferred)* `ModeRNA` (needs full-atom inputs + legacy GPL env) | Given identical predicted 3D queries, how do our geometric search (`DualGeom` / `search3d`) & hybrid reranker compare to gold-standard `US-align` in accuracy and speed? |

---

## 3. Evaluation, Empty-Hit, & End-to-End Speed Protocol

1. **Dual Output Views**:
   - **Primary Unified 3-Bead View**: Every method's raw strictly-monotonic alignment (`≥3 direct C1'` required) → identical `coords_from_alignment_compact` (`P/C4'/C1'`), scored by frozen `tbm_metrics.py` (+ `US-align -TMscore 1 -mol RNA -atom " C1'"` independent audit).
   - **Native `C1'` Appendix View**: `sol1` / `sol2` native single-point builders (fixed seeds, never duplicated to 3-bead) scored under the same `C1'` chain-selection rule.
   - **Shared-Candidate Alignment Ablation**: Lock independent `NW` Top-20 to isolate pure alignment gain across aligners.
2. **Primary Endpoint & Anti-Cherry-Picking Empty-Hit Accounting**:
   - **Primary Metric**: **All-`N` (`n=47`) equal-weight Rank-1 fixed-correspondence `C1'` TM-score** (empty/no-anchor/timeout = `0.0`; never promote Rank-2). Primary pre-registered contrasts: `SeqOnly_PairRidge` vs `sol1` and `sol2` via 10,000-resample PDB-cluster paired bootstrap 95% CI + Holm correction.
   - **Co-Reported**: Hit Rate (`≥3 direct C1'` & `≥70%` cov), All-`N` lDDT & direct `C1'` coverage, RMSD as **conditional mean/median (`n_hit/N`) + pairwise common-success intersection + All-`N` success rates (`≤5 / 10 / 15 / 20 Å`)**, Best@4 (secondary), and a **deployed NW-fallback row** (with fallback time charged).
3. **Brutally Honest Speed & Pareto Accounting**:
   - **Offline DB Build** (one-time per fixed snapshot: `makeblastdb`, `mmseqs`, template `RiNALMo`/Rfam/2D/`mmap`) reported separately + amortized `(build + online) / N` at `N=1, 47, 1000, 10000`. Any per-query dynamic index build is charged **online**.
   - **Online Full Path** (exclusive new `TIMING_LOCK`, identical CPU core set, single-threaded BLAS, `≤4` workers / `≤6` total threads / `≤64 GiB` RSS, GPU 0 RTX 4090): Cold (fresh interpreter 3×) + Warm (1 warmup + 5× balanced AB/BA, models/DB resident, **zero caching of query features/hits**), reporting **single-query P50/P95** AND **batch throughput**, with explicit breakdown (`RiNALMo` / `Rfam` / `2D` / `search+pack` / `Protenix v0.5.0`).
   - **Pareto Plot**: Separate per panel & tier: All-`N` Rank-1 TM vs online sec/query (annotated with Hit Rate & P95), binding every point to one verified executable & output digest.

---

## 4. Staged Execution Roadmap & Track Ownership (If Approved)

| Stage | Est. Wall Time | Track A (`Codex #1`, GPU 0 + CPU) | Track B (`Codex #2`, CPU) | AGY Gate & Stop-Loss |
|---|---|---|---|---|
| **P0a: Freeze & Fixtures** | `30–60 min` | Audit `T5b` zero-3D / dual inputs & `v0.5.0` dependencies; prepare clean standalone `SeqOnly` runner spec | Freeze label-free `POST22_47 × 4,966` pool digests, unified 3-bead/scoring fixtures, compile & fixture-test `US-align` (`-mol RNA -atom " C1'"`) | Seal `P0_FROZEN_INPUTS.sha256`, new `TIMING_LOCK`, pass 6 dev + negative leakage tests (`same-date`/`future`/`same-PDB`/`0-anchor`). Stop-loss: `US-align` >30 min → defer G external search. |
| **P0b: Accuracy & Reference Runs (`POST22_47`)** | `1.5–3 h` | Independently run `SeqOnly_PairRidge` (strict zero-3D: archived-feature replay + fresh online query features) + `T5b Reranker` + `US-align` vs `DualGeom` on shared `6,016` screened pairs | Adapt & run `NW`, `sol2`, `sol1`, `BLASTN` (local + `→NW`), `Rfam` CM-only + `Rfam→NW` fallback (Unified 3-Bead + Native `C1'`) | Blind seal all predictions → AGY runs single unified scorer against GT + PDB-cluster bootstrap + `US-align -TMscore 1` audit. |
| **P0c: Exclusive Paired Speed & Pareto** | `2–4 h` | Under `TIMING_LOCK`: cold/warm full online timing of `SeqOnly` & `G` tier on GPU 0 + identical CPU cores | Under `TIMING_LOCK`: cold/warm 1w & 4w CPU timing of all Tier S/F external baselines & `US-align` pilot | Verify 0 lock overlap, 100% SHA-256, identical-digest accuracy↔speed binding; publish **P0 Report + Pareto Plots**. |
| **P1 (Optional Expand)** | `4–10 h` | Extend to `val39 cut2021` & `val39 prior`; port & bit-verify `ultra-rtbm 0.4.0` accelerated kernels onto `SeqOnly` / `search3d` full-pool vs `US-align` | Build `val39` per-date sub-indexes; add `MMseqs2` / `nhmmer` + `LocARNA` (shared Top-20) | Only run if user approves after reviewing P0 table; hard stop on any leakage or bit-drift. |
