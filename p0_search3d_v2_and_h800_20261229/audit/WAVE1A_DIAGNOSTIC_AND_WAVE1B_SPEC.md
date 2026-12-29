# Wave 1A Audit & Wave 1B Upgrade Spec — Free-End TM-align Structural DP (`tm_mode=1`) + Independent A0 Parity

> **Timestamp**: `2026-12-29 UTC` · **Workspace**: `/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_tbm_p0_search3d_v2_20261229/`
> **Zero Test Data Touched**: All diagnostics below used strictly pre-2021 `dev54` (`39,834` pairs, `0` overlap with `POST22_47`/`val39`/`D=2025H2`/`E=2026`).

---

## 1. Verified Wave 1A Audit Summary

1. **Codex #2 (`§239`, GPU 1 — `79/79` SHA-256 PASS)**:
   - Independent C++ scalar oracle (`oracle/libscalar.so`) built & self-tested;
   - `dev54` dual full-pool `US-align` reference (`39,834` pairs): `-TMscore 1` (`dev54_usalign_reference.json`, mean TM `0.4124`) AND `-TMscore 0` unconstrained structural alignment (`dev54_usalign_structure_diagnostic.json`, mean TM **`0.5557`**, `90.27 s`) — critical catch that `-TMscore 0` is true structural search while `-TMscore 1` fixes residue indices!
   - **H3 Certified Cache Adapter (`ledger/` + `accepted/<build_id>/` + `attach_verified`)**: **`65/65` negative tests PASS** (`0` failures); **`128` clean `train_abc_clean_v2` entities** (`46` positive / `152` slots + `82` `K=0` empty) PASS with `0` reader errors, `0` rejected slots exposed, `0.0` max off-support delta, and `attach_verified` caught `46/46` post-crop 2-anchor cases that bare legacy `v2_bridge.py` accepted!
   - **H1a Shadow Reranker & H2 Synthetic/DDP Contract**: BOTH **PASS** (`111`-col `15,301` params & `108`-col `init_zero_u=True` step-0 bitwise parity, step-1/2 non-zero gradients, col-107 `zero_geom` `13→0` fix verified, 2-rank CPU `gloo` one-empty sync & both-empty zero-update verified; H1a intentionally demonstrated `adverse_decoy_wins_shadow=true` with `0` RNP/production changes).
2. **Codex #1 (`§245`, GPU 0 — `46/46` SHA-256 PASS)**:
   - **A0 Unbounded `R128×C256 (K=8)` GPU Wide Kernel (`libsearch3d_v2_gpu.so`)**: **21 kernels, `0` register/local/stack spill**, `67` parity cases (`50` three-way, lengths `3..4097` incl. `975, 1454, 4096², 4097²`), **`0` mismatches**, `0` CPU fallbacks, `0` drops, peak GPU `3.06 GiB`;
   - **H800 `8,182`-Chain Pool Capacity Probe**: All `8,182` shape pairs + `8,178` observed pairs (`4` explicit 2-point rejects) + all `65` `>768 nt` chains forced wide+fine on GPU, `0` CPU fallbacks, `0` drops, `0` replay mismatches, peak GPU `4.15 GiB`;
   - **A2 Legacy T2 Sentinels**: `0` legacy calls (`legacy_read=0, direct_geom=0, contours=0, backfill=0, shortlist=0`).

---

## 2. Root-Cause Breakthrough on `dev54` Mechanism Gate (First-Principles Math Fix!)

Comparing Codex #1's `dev54` results against Codex #2's `dev54` `US-align (-TMscore 0)` exposed why BOTH `G0` (`0.4515`) and even Exhaustive `+12×4` (`0.4665`) trailed `US-align (-TMscore 0)` (`0.5557`) by `-0.09 TM` — EVEN ON THE EXACT SAME `(query, template)` PAIR (`6svs_1` vs `row 2126`: `0.3833` vs `0.6167`; `3f4h_2` vs `row 194`: `0.0966` vs `0.3276`; `2k96_1` vs `row 568`: `0.2474` vs `0.4762`):

1. **Bug #1 (`OPEN = 8.0, EXT = 0.4` in Structural DP)**: Legacy code copied sequence-NW gap penalties (`OPEN=8.0, EXT=0.4`) into structural DP whose maximum cell match score is only `1.0` (`1/(1+d^2/d0^2)`), making a single structural bulge/gap cost `8.7` perfectly aligned residues! Standard `TM-align`/`US-align` structural DP uses **`OPEN = 0.6, EXT = 0.0, shift = 0.0`**!
2. **Bug #2 (Global Penalized End-Gaps vs Free-End Semi-Global DP)**: Legacy border penalty `-8.0 - 0.4*(k-1)` forced unequal-length chains to pin overhanging ends together across artificial mid-chain gaps. Standard structural DP uses **free start & end gaps (`border = 0.0`, optimal traceback endpoint over last row `i=n` OR last column `j=m`)**!
3. **Bug #3 (Unweighted Kabsch vs IRLS TM-Kabsch)**: Unweighted Kabsch lets distant outlier tails (`>15 Å`) pull the superposition off the aligned structural core. Adding **4-step Iteratively Reweighted FP64 Kabsch (`w_r = 1 / (1 + d_r^2 * scale)^2`)** inside `refine()` (zero extra DP passes!) recovers nearly 100% of `US-align (-TMscore 0)` on the exact same `dev54` pairs:

| `dev54` Pair | Legacy Exhaustive (`OPEN=8.0`, global, unw) | Free-End (`OPEN=0.6`, unw) | **Free-End (`OPEN=0.6`) + 4-Step IRLS** | `US-align (-TMscore 0)` |
|---|---:|---:|---:|---:|
| `6svs_1` vs `row 2126` | `0.3833` | `0.5290` | **`0.6146`** | `0.6167` |
| `3f4h_2` vs `row 194` | `0.0966` | `0.1367` | **`0.3181`** | `0.3276` |
| `2k96_1` vs `row 568` | `0.2474` | `0.3106` | **`0.4507`** | `0.4762` |
| `5xwp_2` vs `row 1313` | `0.1342` | `0.1651` | **`0.3191`** | `0.3372` |
| `4jrc_1` vs `row 1794` | `0.2342` | `0.4200` | **`0.4234`** | `0.4236` |
| `4x4o_2` vs `row 890` | `0.3235` | `0.4312` | **`0.4820`** | `0.5057` |

---

## 3. Exact Frozen Specification for `tm_mode=1` (`TM-align Structural DP Mode`)

**CRITICAL COMPATIBILITY RULE**: Legacy **`tm_mode=0` (`G0`: global borders, `OPEN=8.0, EXT=0.4, shift=0.075`, unweighted Kabsch)** MUST remain **100% UNCHANGED** in `libsearch3d_v2_gpu.so` (preserving exact A0 parity vs frozen P0/P1!). Add **`tm_mode=1`** cleanly alongside it using the exact same `R128×C256 (K=8)` unbounded GPU engine:

1. **Free-End Semi-Global Structural DP (`tm_mode=1`)**:
   - Cell match score (FP32, no fast-math): `s(i, j) = 1.f / (1.f + d2 * scale)` (where `scale = 1.f / d0(n)^2`, `shift = 0.f`).
   - Gap penalties (FP32): `OPEN = 0.6f`, `EXT = 0.0f`.
   - Top & left global borders: `H[0, j] = 0.f` (`0 <= j <= m`), `H[i, 0] = 0.f` (`0 <= i <= n`), `E[i, 0] = BAD`, `F[0, j] = BAD` (`BAD = -1.e12f`).
   - Recurrence for `1 <= i <= n, 1 <= j <= m` (exact same tie-break order as `tm_mode=0`):
     - `vi = F[i-1, j] - EXT`, `vo = H[i-1, j] - OPEN`, `tr_v = (vi >= vo) ? 4 : 0`, `F[i, j] = (vi < vo) ? vo : vi`
     - `hi = E[i, j-1] - EXT`, `ho = H[i, j-1] - OPEN`, `tr_h = (hi >= ho) ? 8 : 0`, `E[i, j] = (hi < ho) ? ho : hi`
     - `best = H[i-1, j-1] + s`, `side = 0`; if `F[i, j] > best` then `best = F[i, j], side = 1`; if `E[i, j] > best` then `best = E[i, j], side = 2`; `H[i, j] = best`; trace byte = `tr_v | tr_h | side`.
   - **Optimal Free-End Traceback Start `(end_i, end_j)`** (deterministic tie-break):
     - Scan all `j` in `1..m` at `i = n` (bottom edge `H[n, j]`), and all `i` in `1..n` at `j = m` (right edge `H[i, m]`);
     - Strict greater `>` updates winner; on exact equality, scan order is: bottom edge `j = 1..m` FIRST (smallest `j` wins on equal score), then right edge `i = 1..n-1` (smallest `i` wins on equal score).
     - Note: `out[k] = -1` for all `k >= end_i`, traceback from `(end_i, end_j)` until `i == 0 || j == 0`, then `out[k] = -1` for all remaining `k < i`.
2. **4-Step IRLS Weighted FP64 Kabsch (`refine_irls` in `tm_mode=1`)**:
   - Given aligned pairs `{(q_i, t_j) : path[i] = j >= 0}`:
     - Initialize uniform weights `w_r = 1.0` for all matched pairs (`hits < 3` -> `TOO_FEW`, preserve prior pose).
     - Run `k = 0..3` (`4` fixed IRLS steps):
       1. Weighted FP64 Kabsch (`from_cov` with normalized weights `w_r / sum_w`, exact same Jacobi order & proper rotation `det = +1`, fail-safe: if weighted `fit_pose` returns status `1..4` or `sum_w <= 1e-12`, break and keep previous valid pose);
       2. Compute exact FP64 TM-score: `tm_k = (1 / n) * sum_{r} 1 / (1 + d2_r * scale)`;
       3. Track the best `(tm_best, pose_best)` across `k = 0..3` (strict `tm_k > tm_best` updates);
       4. Update weights for next IRLS step: `inv = 1.0 / (1.0 + d2_r * scale); w_r = inv * inv`.
     - Feed `pose_best` as the updated pose for the next DP iteration AND compare `tm_best` against the pair's running `result.tm` incumbent (saving `(pose_best, path)` atomically paired!).
3. **Stage-1 Coarse Seeds (`P6 × I3` for `tm_mode=1`)**:
   - Keep original 4 seeds (`0`: identity, `1`: uniform stretch, `2`: prefix-8, `3`: suffix-8) AND add **2 zero-cost shifted center seeds**:
     - `seed 4`: center half `b = max(3, floor(k / 2))`, query start `floor((n - b) / 2)`, template start `floor((m - b) / 2)`;
     - `seed 5`: mid-8 `b = min(8, k)`, query start `floor((n - b) / 2)`, template start `floor((m - b) / 2)`.
   - Stage 2 keeps the exact frozen `+12 × 4` pure-geometry seeds (skipping duplicates cleanly) with `tm_mode=1` + `refine_irls` (incumbent preserved, `64 raw + 64 diverse`, `K = 128`).

---

## 4. Wave 1B Parallel Assignments (Before Wave 1C Formal `TIMING_LOCK` Blind Benchmarks)

- **Codex #1 (GPU 0, `§246`)**:
  1. Freeze/preserve Wave 1A `tm_mode=0` (`G0`) intact; add `tm_mode=1` (`Free-End, OPEN=0.6, EXT=0.0, shift=0.0`, 4-step IRLS FP64 Kabsch, `P6×I3` coarse + `+12×4` fine) into `libsearch3d_v2_gpu.so` (keeping `R128×C256 K=8`, `0` spill, `0` CPU fallback!);
  2. Run `a0_tm1_parity_report.json` (`67` boundary/long cases `3..4097` incl. `4096²/4097²`, short fast-warp vs forced-tiled vs scalar CPU `0` mismatch + `ptxas_tm1_report.json` `0` spill!) + `h800_pool8182_tm1_probe.json`;
  3. Re-run **`dev54` (`39,834` legal pairs)** with `tm_mode=1` (`G1_tm1`), saving `dev54_tm1_results.json` and comparing BOTH against Exhaustive `tm_mode=1` AND against Codex #2's `dev54_usalign_structure_diagnostic.json` (`-TMscore 0`, read-only)! **Still NO `POST22_47`/`val39` until Wave 1C!**
- **Codex #2 (GPU 1, `§240`)**:
  1. **Immediately independently certify Codex #1's frozen Wave 1A `libsearch3d_v2_gpu.so` (`tm_mode=0`, `G0`)** against Codex #2's independent C++ scalar oracle `oracle/libscalar.so` (short fast-warp + forced-tiled + long `>768` up to `4097`, plus `dev54` spot-check & cross-audit against `dev54_usalign_structure_diagnostic.json`) → save `wave1b_a0_independent_parity.json`;
  2. Implement independent C++ scalar oracle for **`tm_mode=1`** (`oracle/libscalar_tm1.so`, exact Section 3 spec, zero shared code with Codex #1) + self-test → ready to cross-certify Codex #1's GPU `tm_mode=1` kernel in seconds at start of Wave 1C!
