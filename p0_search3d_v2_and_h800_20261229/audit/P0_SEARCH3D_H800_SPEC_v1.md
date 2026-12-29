# P0 Unbounded Two-Stage GPU `search3d v2` + H800 `Flagship V1-0630` Integration — Frozen Specification (`v1.0`)

> **Status**: **3-PARTY CONVERGED & FROZEN** (`2026-12-29 UTC`)
> - Round 1: `r1_agy.md` (`ec2ef1da48a8...`) · `r1_codex1.md` (`56a643ec99c0...`) · `r1_codex2.md` (`c71d79c81fc5...`)
> - Round 2: `r2_synthesis.md` (`93711b0737a4...`) · `r2_codex1.md` (`5d43c10318be...`, CONVERGED) · `r2_codex2.md` (`d10a19764d63...`, CONVERGED)
>
> **Workspace Root**: `/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_tbm_p0_search3d_v2_20261229/`
> - AGY Audit & Lock Root: `audit/` (exclusive lock: `audit/TIMING_LOCK`)
> - Codex #1 Work Root (GPU 0, CPU `32-47,96-111`, ≤6 threads / ≤64 GiB RAM): `codex1_gpu0_search3d_v2/`
> - Codex #2 Work Root (GPU 1, CPU `48-63,112-127`, ≤6 threads / ≤64 GiB RAM): `codex2_gpu1_audit_and_h800/`
>
> **Absolute Non-Negotiable Red Lines**:
> 1. **100% READ-ONLY** on `/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/group_sync_20261218/` and `/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_protenix_v1_0630_20261226/` (live 2×H800 `Flagship` Stage 2 active — ZERO writes!).
> 2. **ZERO ACCESS** to `E=2026`, `Sealed71`, `Lockbox`, `test_post2021_primary_SEALED.parquet`, `.claude/claude-mem`, or any test GT during algorithm/kernel execution (ONLY AGY touches test GT once blind bundles are sealed).
> 3. **ZERO WRITES** to frozen P0/P1/Phase 1–4 directories.
> 4. **Strict track separation**: Pre-2021 benchmark panels (`POST22_47`, `val39 cut2021`, `val39 prior`) use `Protenix v0.5.0` ONLY; `2025-06-30` H800 adapter work is explicitly labeled engineering track (`<=2025-06-30` / `rules257`) and NEVER mixed into pre-2021 paper claims.

---

## Part A — P0 Core Optimization (`A0` Unbounded Wide Kernel + `A1` Two-Stage `search3d v2` + `A2` `PairRidge` Integration)

### A0. Unbounded 2D Rectangular Tiled-Wavefront GPU Kernel (`m > 768`)
1. **Routing & Axis Preservation**:
   - Query axis is strictly `n` (`d0(n)` normalization), template axis is strictly `m`. **NO axis transposition.**
   - Fast path (`m <= 768` and index/pitch/capacity within frozen v2 limits): keep frozen warp register kernel (`width[]={1,2,4,8,16,24}`, `W=32`) untouched. Expose an explicit **forced-tiled debug flag** (`force_tiled=True`) to cross-verify `m <= 768` against the wide kernel.
   - Wide path (`m > 768`, or any pair exceeding fast-path constraints): **GPU 2D rectangular tiled-wavefront kernel**, fixed tile geometry **`R = 128` rows × `C = 256` columns (`K = 8` cols/lane, `W = 32` lanes/warp, `4` independent warps/CTA)**!
   - Missing `C1'` coordinates follow frozen compaction rules (`compact -> original` bi-directional index); report BOTH original template length AND compacted effective `(n, m)` AND actual kernel dispatched (`fast_warp` vs `wide_tiled`). **Zero CPU fallback, zero silent row drops.**
2. **Exact Affine State & Boundary Semantics**:
   - Exact frozen scoring: mode 2 cell `1.f / (1.f + d2 * scale) - 0.075f`, `scale = 1.f / d0(n)^2`, `OPEN = 8.f`, `EXT = 0.4f`; FP64 one-sided Jacobi SVD proper rotation (`det = +1`), identical tie-break order (`diag`, `vertical/E`, `horizontal/F`, open vs extend) extracted directly from frozen scalar reference (`affine_ref.so` / `ultra_affine_v2.cu`). **NO `--use_fast_math`**, verify FTZ/FMA contraction parity.
   - Tile boundaries carry full state: top edge `(H, F)`, left edge `(H, E)`, top-left corner `H` (assert consistency), plus exact valid masks & traceback state `(H/E/F)` across tile borders without re-selecting `H` at boundaries.
   - Direction pool layout: `((t * 8 + k) * 32 + lane)` (`159 * 256` bytes/tile = `1.3975 MiB` at `730×1454`, `19.875 MiB` at `4096×4096`, `21.777 MiB` at `4097×4097`; 104 tail-block addressing cases verified collision-free).
   - **Checked `uint64` Memory Budget (`<= 12 GiB` total device peak incl. CUDA context/runtime/buffers/margin)**: direction pool sub-budget `min(8 GiB, remaining_after_context_and_buffers)`, computed over simultaneously in-flight `pair × pose`. If exceeded: (1) shrink batch → (2) serialize poses → (3) GPU-only row-strip checkpoint & on-demand recompute traceback. If even minimum active frontier + input/output exceeds capacity or `uint64` overflows, fail-closed with explicit **`RESOURCE_EXHAUSTED`** (never fall back to CPU!).
   - Keep **scoring pose and scored mapping paired** (never mix updated pose with prior-iteration path!).
3. **A0 Mandatory Verification Gates (PASS Required Before Formal Benchmarks)**:
   - `ptxas -v` report: target **0 register spill** (`0` spill loads/stores) and explicit static/dynamic shared memory & register counts logged.
   - **Triangular Parity Suite**: short pairs (`m <= 768`) compare `independent_scalar_cpu` vs `frozen_gpu` vs `forced_tiled_gpu`; long pairs (`m > 768`) compare `independent_scalar_cpu` vs `wide_tiled_gpu`. (If frozen GPU & scalar CPU have any pre-existing historical FP diff, document exact diff table first and never claim false bitwise identity across them.)
   - Mandatory boundary lengths: `{0,1,2}` (explicit reject) and `{3,7,8,9,31,32,33,127,128,129,255,256,257,511,512,513,767,768,769,975,1454,1535,1536,1537,4095,4096,4097}` + dual-long (`4096×4096`, `4097×4097`) + corner-spanning gaps, all-ties, collinear/duplicate/mirror points, missing-C1' compaction, forced low-arena chunking & GPU checkpoint-recompute, 3× batch-order/pose-concurrency permutations.
   - **8,182-Chain H800 Pool Capacity Probe** (explicitly labeled synthetic equal-length capacity probe — NOT eligibility-filtered retrieval!): read-only load `v2_clean/rna_tpl/pool/registry_v2.json` + `v1_rna_tpl/pool/observed.npy`, verify all `8,182` rows (including all `65` chains with `orig_len > 768`, `max=975`), log compacted lengths & forced wide-kernel execution on all `65` long chains, `0` CPU fallback, `0` dropped, exact peak VRAM & latency.

### A1. Two-Stage Pure-Geometry GPU `search3d v2`
1. **Stage 1 (Full-Pool Unbounded Coarse Screen)**:
   - Run full legal pool using unbounded **`P4 × I3`** (preserving per-iteration DP→traceback→refit; host only downloads final coarse scores + winning stage-1 state/pose for shortlisted rows).
   - Stable sort by `(-coarse_tm_unrounded, legal_row)` (original pool row ID).
   - Shortlist **`K = 128` (`64 raw + 64 diverse`)**:
     1. Take first `64` rows by `(-coarse_tm, legal_row)`, recording both `seen_pdb` and `seen_uid` independently;
     2. Scan remaining rows in order, admitting rows where **`pdb not in seen_pdb AND uid not in seen_uid`** (two independent sets, NOT tuple dedup!) until `64` diverse rows added;
     3. Backfill any remaining slots up to `min(128, n_legal)` in original rank order.
     4. Also log raw-only `Top-128` recall on `dev58`.
2. **Stage 2 (GPU Pure-Geometry Fine Refinement on Shortlisted Candidates)**:
   - **100% pure 3D geometry** — **NO sequence-NW seed, NO `d0` annealing** inside `ours_search3d_v2_gpu`.
   - Preserve Stage-1 winning `(pose, map, tm)` as **non-degrading read-only incumbent**.
   - Run **up to `+12` additional pure-geometry seeds × `4` Kabsch-DP iterations** (max `48` extra DP passes/pair; exact standard `d0(n)` objective throughout; update incumbent ONLY on strict `tm > best_tm`; tie-break: `incumbent > seed_id > iter_id > legal_row`):
     - `seed 0`: continue `4` iterations from Stage-1 winning scored pose;
     - `seeds 1–3`: length `b = max(3, floor(k / 2))` (`k = min(n, m)`) at center `(0.5, 0.5)`, `(0.25, 0.25)`, `(0.75, 0.75)` with start `clip(floor(p * (L - 1) - (b - 1) / 2), 0, L - b)`;
     - `seeds 4–7`: length `b = max(3, floor(k / 3))` cross-percentile anchors `(0.25, 0.50)`, `(0.50, 0.25)`, `(0.50, 0.75)`, `(0.75, 0.50)` using the same start formula;
     - `seeds 8–10`: gapless sliding windows of length `b = min(8, k)`, stride `max(1, floor(k / 16))` on both query & template (always including final end-aligned window), ranked by `(internal_pairwise_dist_RMS / d0(n), q_start, t_start)`, picking top `3` **distinct signed offsets `t_start - q_start`**;
     - `seed 11`: contiguous half-segment of length `max(3, floor(matched / 2))` along the Stage-1 winning matched correspondence minimizing `(sum_sq_residual, start_idx)` under the Stage-1 winning pose.
   - Missing-residue discontinuity guard: skip any fragment window spanning a missing-C1' original-index gap (no stitching across breaks); skip degenerate (`<3` distinct non-collinear points) or duplicate correspondences with explicit skip-reason codes.
   - **Dynamic Continuation Backfill**: If downstream dedup yields fewer than required candidates (`<4` for `G1`, `<20` for `R1`, or `<10` usable geometric rows AFTER `S10` key occupancy for `R2`!), refine the next batch of up to `128` unrefined rows in original Stage-1 order, merge into the refined pool, re-rank and re-select until satisfied or legal pool exhausted (all continuation time counted in wall clock; `G1` never modified by extra `R2` refinement!).
3. **Pre-2021 Dev Mechanism Gate (`dev58`, ZERO Test-GT Tuning!)**:
   - Use AGY-verified `audit/dev58_legal_manifest.json` (`58` pre-2021 RNAs from `reranker_refit/dev_queries.json` present in `templates_le2021_4966.pkl`, `0` PDB overlap with `POST22_47`/`val39`/`D=2025H2`, strict `Q-60d` + non-self legal rows).
   - Codex #2 runs full-pool `US-align` (`-TMscore 1 -mol RNA -atom " C1'"`) on `dev58`; Codex #1 & #2 verify `64+64` (and `raw128`) Stage-1 recall & Stage-2 recovery against both `US-align` and exhaustive fine reference (`Top-1 >= 99%`, `Top-4 >= 98%`, stratified `>= 95%`, noting exact 95% binomial lower bound for `n=58` honestly; synthetic rigid/shift/noise stress-test reported separately). **NEVER tune seeds/K on `POST22_47` or `val39`!**

### A2. Pre-Registered 5-Arm Benchmark & `PairRidge` Integration Contract
All `T5b` (`4,966` pool) and `T3` (`7,925` pool) weights, thresholds, `pLDDT/pTM` gate, 5-sample agreement weights, medoid, z-norm, and blend remain **100% FROZEN** (ZERO refit). Legacy `T2` file reads and `direct_geom` / `contours` / `backfill` MUST be wrapped with **raising exception sentinels (`0` calls guaranteed in `R1`/`R2`)**.

| Arm ID | Exact Definition | Primary Comparison |
|---|---|---|
| **`G0`** (`ours_search3d_gpu_unbounded`) | Single-stage unbounded GPU `P4×I3` (Top-4 distinct PDB & UID) | A0 parity vs frozen P0/P1 `ours_search3d_gpu` + zero CPU fallback proof |
| **`G1`** (`ours_search3d_v2_gpu`) | Two-stage unbounded pure-geometry GPU `search3d v2` (Top-4 distinct PDB & UID) | Primary pure-3D comparison vs `ext_usalign_3d` (POST22 full / val39 NW128) & `G0` |
| **`R2`** (`ours_search3d_v2_reranker_mix20`) | **Primary faithful T2-replacement**: First occupy `S10` (from SeqOnly order, 2 independent sets `seen_pdb`, `seen_uid`), then scan **raw non-independently-deduplicated** refined `G` stream for `G10` avoiding both sets (triggering continuation backfill if usable `< 10`!), interleave `S1,G1,...,S10,G10`; explicitly GPU-refine & time any `S10` rows missing a v2 mapping; feed into frozen `PairRidge` | Primary multimodal comparison vs frozen `R0` (`ours_t5b/t3_reranker_3d`) |
| **`R1`** (`ours_search3d_v2_reranker_geom20`) | Pure-3D-shortlist multimodal reranker (`20` distinct-PDB/UID `v2` Geom rows, no full-pool SeqOnly retrieval; per-candidate PairRidge features still computed identically) | Pure geometric candidate supply vs `R0` and `R2` |
| **`R3`** (`ours_search3d_v2_map_ablation`, `POST22_47` only) | Fixed legacy `R0` 20 candidate IDs paired with `v2` mappings vs legacy `R0` mappings (isolates mapping quality vs candidate recall) | Attribution diagnostic on `POST22_47` |

- **Timing (`audit/TIMING_LOCK`)**: Parent holds lock from before spawning child until all children exit & fsync. Record `1w` and `4w` (`3` cold, `1` warmup + `3` warm; plus exact matcher-only vs multimodal vs end-to-end breakdown). Strict `>30×` check uses unrounded ratio `t < t_ref / 30` (`POST22` `< 1.276667 s`, `val39 cut2021` `< 1.939000 s` vs NW128, `val39 prior` `< 2.584000 s` vs NW128; NEVER mix NW128 with full-pool extrapolated numbers!).
- **Independent AGY Scoring (`20,000` PDB-cluster paired bootstrap, same cluster draws across `val39` clocks)**: All-N reporting (failures = `0` on TM/lDDT/success; common-success RMSD + All-N `50 Å`-censored RMSD; `n_hits` non-decreasing). Pre-registered non-inferiority bounds (`new − old`): `TM LCB >= -0.01`, `lDDT LCB >= -0.01`, `RMSD UCB <= +0.5 Å` (Holm-corrected across pre-registered primary comparisons; report small-sample inconclusive honestly, never equate `p > 0.05` with equivalence).

---

## Part B — H800 `Flagship V1-0630` Integration Blueprint & 4090 Phase-1 Contract (`H4 → H3 → H1a → H2`)

### B1. Unanimous Architecture Priority & Hard Safety Rules
- **Priority Order**: `H4` (strict 4090/H800 staged isolation) → `H3` (physically pre-filtered certified `M2-v1.2` cache & verifier) → `H1a` (single-chain pure-RNA read-only shadow reranker & falsification controls) → `H2` (post-`Flagship@2500` frozen-host gated template branch, `V2RNATemplateBridge` 111-col Post-MSA primary vs `NativeRNATemplateEmbedder` 108-col Pre-MSA explicit `init_zero_u=True` competitor) → **`H1b` & Pass-2 3D injection & self-seen Pass-1 training STRICTLY OFF/DEFERRED!**
- **Causal Leakage Ban**: NEVER use `Raw V1-0630` or `Flagship` Pass-1 3D predictions on `<=2025-06-30` training structures to train any template branch or fit thresholds.

### B2. `H3` Certified Cache Adapter & `attach_verified` Wrapper (4090 Phase-1 Executable!)
1. **Physical Root Separation (Zero Risk to Unmodified Legacy Readers!)**:
   - `ledger/`: full audit record (`manifest.json`, `query_ledger.jsonl`, `hit_ledger.jsonl` with unrounded `float64` `t3_score`, raw bits, Rfam CM/E-value/cov, `rules257` status, `gate_pass` & `gate_reason`, explicit `null` for unrun source fields).
   - `accepted/<build_id>/`: immutable, content-addressed, atomically published legacy-compatible view (`index.json` + `.npz` matching `build_rna_tpl_v2.py:664-716` exact keys/dtypes) containing **ONLY gate-passed `std_le95` slots** (top-4 exposed identically to train & eval, all K-axes sliced together; `K=0` writes **NO `.npz`**; `high_id` and `search3d_shadow` strictly in separate directories!).
2. **Exact Deterministic Hard-Gate Contract** (evaluated AFTER full `rules257` verification — explicit exceptions, NEVER relying on `assert`! — and single-pass medoid scoring on the eligible set; NEVER re-score post-gate!):
   - Legal & clean allowlist: real `snapshot_sha256` match, verified `allowed`, `release <= revision <= min(2025-06-30, q_date - 60d)`, `tpl_pdb != q_pdb`, `0.5 <= len_t/len_q <= 2.0`, `schemeI_rd == 0`, `late_rev == 0`, not in `banned_de`.
   - `std_le95`: `tpl_seq != q_seq`, `M = n_aligned >= 2`, `20 * n_match <= 19 * M` (`N` excluded from matches).
   - Quality gate (all must hold; `D = n_direct` non-interpolated finite `C1'` correspondences, `L = orig_q_len`, `T = orig_t_len`):
     - `finite(t3_fp64) AND t3_fp64 >= tau` (explicit fixture `tau` on 4090 — labeled `fixture_uncalibrated`, default production flag OFF until independently calibrated on H800!)
     - `10 * D >= 7 * L` AND `2 * M >= T` AND `D >= max(3, ceil(L / 2))`
     - `(5 * n_match >= 3 * M) OR shared_rfam_ok` (where `shared_rfam_ok` requires same certified Rfam 15.0 CM, both independent `E <= 1e-5`, both full-chain cov `>= 0.60`; Rfam NEVER relaxes `t3/D/M`!).
3. **Dual-Layer Reader Verification (`bare_legacy` + `attach_verified`)**:
   - Test unmodified legacy `v2_bridge.py` (`V2RNATemplateProvider`) & `t002_rna_template.py` (`NativeRNATemplateEmbedder`) ABI compatibility on `accepted/<build_id>/` (separately reporting bare legacy `>=2` post-occlusion behavior);
   - Build & test **`attach_verified`** wrapper in our new tree that re-verifies unique `C1'` representative binding, same-chain mask, and **`>= 3` non-collinear direct anchors AFTER sampling, occlusion, and spatial cropping**, clearing failing slots and updating `rna_tpl_has=False` + provenance!
   - **Mandatory `>= 20` Adversarial Negative Tests** (exact `Q-60`/`Q-59`, leap day, late revision only, self PDB, banned PDB, exact-seq in `std`, `19/20` vs `20/21`, all-`N`, `allowed` non-bool, tampered `snapshot_sha256`, prefix key collision, corrupted/missing NPZ when `K>0`, `high_id` in train, `search3d` disguised as `seqonly`, `missing_rinalmo` uncalibrated off, multi-token C1' ambiguity, 2-anchor post-crop/occlusion fail, all-occluded empty skip, threshold boundary float, empty rank).
   - **Bounded Real-Entity Smoke (`<= 128` clean `train_abc_clean_v2` entities, strictly READ-ONLY on source files!)**: must include BOTH `>=1` non-empty positive entity AND `>=1` `K=0` empty entity so both active and bypass paths are truly exercised!

### B3. `H1a` Shadow Reranker & `H2` Contract Tests (4090 Phase-1 Executable!)
- **`H1a` (`h1a_shadow_reranker.py`)**: Single-chain pure RNA ONLY; **hard bypass for ALL RNP / multichain / ligand targets (`0` index changes, bitwise identical coordinates/scores/indices!)**; independent pre-gated `SeqOnly` support (`>= 2` independent PDB + distinct sequence cluster, direct cov `>= 0.7`, leave-one-sample-out diagnostic); 4 falsification controls (score shuffle, mis-folded template-similar decoy, zero-geom same-mask, coordinate+frame shuffle).
- **`H2` (`h2_contract_tests.py`)**: Synthetic 4090 contract test for **Post-MSA `V2RNATemplateBridge` (`c_z=128`, `111`-col, `15,301` params, `W0=0`, last-cycle only, `mutual_consistency=False`, `cap=0.015`, plus fixed col-107 `zero_geom` preserving identical frame-valid mask!)** vs **Pre-MSA `NativeRNATemplateEmbedder` (`108`-col, explicit `init_zero_u=True`, re-verified frozen host whitelist!)**:
  - Step-0 bitwise output parity (empty, `K=0`, all-rejected, all-occluded, ONEHOP, active zero-init);
  - Step-1 non-zero finite gradient on output projection + Step-2 internal gradients;
  - Direct residual `0.00000000` outside intra-chain RNA support;
  - CPU `gloo` 2-rank DDP synthetic test: 1 empty rank participates cleanly in collective sync; both-empty skips optimizer step, weight decay, and EMA cleanly!

---

## Part C — Phase-1 Execution Schedule (Wave 1A → Wave 1B → AGY Independent Audit)

1. **Wave 1A (Parallel Immediately, Zero Cross-Dependency)**:
   - **Codex #1 (GPU 0)**: A0 wide kernel (`R128×C256`, `K=8`) + `ptxas -v` + synthetic boundary/forced-tiled parity + `8,182`-chain H800 pool capacity probe + A1/A2 implementation (`search3d v2` + `G0/G1/R2/R1/R3` + legacy T2 sentinels) + `dev58` `search3d v2` run!
   - **Codex #2 (GPU 1)**: Independent C++ scalar oracle + `dev58` full-pool `US-align` reference + `H3` certified `ledger/accepted` adapter & `attach_verified` & `>=20` negative tests & `<=128` clean entity test + `H1a` shadow falsification harness + `H2` synthetic step-0/grad/col-107/DDP-gloo contract tests!
2. **Wave 1B (Cross-Audit & Exclusive `TIMING_LOCK` Blind Benchmarks)**:
   - Codex #2 independently verifies Codex #1's A0 wide kernel against Codex #2's scalar oracle (`0` mismatch!) AND computes `dev58` Stage-1/Stage-2 recall vs Codex #2's `US-align` reference!
   - Once A0 parity + `dev58` recall pass, Codex #1 runs formal `TIMING_LOCK` blind benchmarks (`G0, G1, R2, R1, R3` on `POST22_47`, `val39 cut2021`, `val39 prior`) exclusively while GPU 1 / Codex #2 is idle!
3. **AGY Independent Audit & Delivery**:
   - AGY runs independent GT scoring (`20,000` PDB-clustered bootstrap across all 3 panels & 5 arms vs frozen P0/P1 baselines) + global SHA-256 & `TIMING_LOCK` audit + delivers final P0 + H800 integration handoff report.
