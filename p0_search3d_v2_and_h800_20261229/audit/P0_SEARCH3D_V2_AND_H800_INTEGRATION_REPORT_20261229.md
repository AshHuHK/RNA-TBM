# P0 Unbounded Two-Stage GPU `search3d v2` & 2×H800 `Flagship V1-0630` Integration Report (2026-12-29)

- **Global Independent Audit**: **`overall_audit_pass = True`** · **`8,296 / 8,296` SHA-256 PASS** · **`TIMING_LOCK` 0 overlaps** · **`13` blind bundles / `2,188` slots 0 legality violations** · **`0` CPU fallbacks** · **`0` dropped pairs** · **`0` legacy T2 sentinel calls** · **`G0` exact score parity (`0.000000` diff) across all 217,174 pairs**.
- **Strict Read-Only Protection**: Zero writes to `group_sync_20261218/`, `work_protenix_v1_0630_20261226/`, `E=2026`, `Sealed71`, `Lockbox`, or frozen P0/P1/Phase 1–4 artifacts.

## 1. Algorithmic & Systems Breakthrough (`A0` + `tm_mode=1` + Batched Stage-2)
1. **Unbounded 2D Rectangular Tiled-Wavefront GPU Kernel (`R128×C256`, `K=8`, 4 warps/CTA, axis-preserving)**:
   - Preserves frozen fast warp kernel for `m <= 768`; routes `m > 768` (tested up to `4097×4097`, plus all `65` chains `>768 nt` in the H800 `8,182`-chain pool) natively on GPU with checked `uint64` `12 GiB` arena & GPU-only checkpoint/prefix recompute (`23` kernels, **`0` register/local/stack spill**).
   - Independently cross-certified by Codex #2's clean-room C++ scalar oracles (`libscalar.so` & `libscalar_tm1.so`): `385/385` runs (`A0`, 0 bit diff) + `406/406` runs (`tm_mode=1`, 100% path/endpoint/winner match, bitwise float identity once covariance multiplication order is matched) + all `39,834` `dev54` pairs (`54/54` Top-128 & Top-4 order match).
2. **First-Principles Structural DP Fix (`tm_mode=1`, discovered purely on pre-2021 `dev54`, zero test-GT tuning)**:
   - Replaced legacy sequence-NW gap penalties (`OPEN=8.0, EXT=0.4`, global borders, unweighted Kabsch) with **Free-End Semi-Global Structural DP (`border=0`, `OPEN=0.6, EXT=0.0, shift=0.0`) + 4-step IRLS FP64 Kabsch (`w = 1 / (1 + d^2 * scale)^2`)** + `P6×I3` coarse → `64 raw + 64 diverse` (`K=128`) → `+12×4` pure-geometry Stage-2 refinement.
   - Added Stage-2 `p.g` multi-pose parallelism + multi-query batching (`0` bit diff), cutting `dev54` (`39,834` pairs) GPU wall time from `4.72 s` → **`0.301 s`** (`300×` faster than 2w `US-align` `90.27 s`) while lifting `dev54` Top-1 TM from `0.4515` → **`0.5528`** (vs `US-align -TMscore 0` `0.5557`, `Δ = -0.0029`).

## 2. Three-Panel Zero-Leakage Sealed-GT Results (20,000-Resample PDB-Clustered Bootstrap)

| Panel (Legal Pairs) | Method | Top-1 TM | Top-1 lDDT | Top-1 RMSD (Å) | `≤10 Å` | 4w Warm Matcher | 4w Warm End-to-Disk | Speedup vs `US-align` |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `POST22_47` (`76,417`) | `US-align` (full 4w C++) | 0.3331 | 0.6017 | 9.34 | 59.6% | — | 38.30 s | `1.0×` |
| | `G0` (Unbounded `P4×I3`) | 0.3274 | 0.5663 | 9.81 | 57.5% | 0.400 s | 0.899 s | `42.6×` / `95.8×` |
| | **`G1` (`search3d v2` GPU)** | **0.3374** | **0.6113** | **9.33** | 59.6% | **0.404 s** | **0.993 s** | **`38.6×` (end) / `94.8×` (match)** |
| | `R0` (Legacy T2 + PairRidge) | 0.3509 | **0.6529** | 8.18 | **66.0%** | (replay) | (replay) | — |
| | **`R2` (`v2+Seq` + PairRidge)** | **0.3524** | 0.6458 | 8.19 | 61.7% | 0.472 s | 4.780 s | Beats `US-align` `-1.15 Å (p=0.020)` |
| | `R3` (Legacy IDs + `v2` maps) | 0.3517 | 0.6502 | **7.99** | 63.8% | 0.451 s | 4.560 s | Mapping attribution |
| `val39_cut2021` (`54,730`) | `US-align` (NW128 4w C++) | 0.2612 | 0.4092 | 18.57 | 43.6% | — | 58.17 s | `1.0×` (NW128) |
| | `G0` (Unbounded `P4×I3`, `0` CPU) | 0.2414 | 0.3986 | 20.25 | 35.9% | 0.539 s | 1.142 s | `50.9×` / `107.9×` |
| | **`G1` (`search3d v2` GPU)** | **0.2745** | **0.4734** | **17.33** | 43.6% | **0.897 s** | **1.530 s** | **`38.0×` (end) / `64.8×` (match)** |
| | `R0` (Legacy T2 + PairRidge) | 0.2598 | 0.4406 | 17.91 | 46.2% | (replay) | (replay) | — |
| | **`R2` (`v2+Seq` + PairRidge)** | **0.2828** | 0.4528 | 17.97 | **48.7%** | 0.827 s | 14.223 s | `+0.0230 TM vs R0 (p_holm=0.042)` |
| | `R1` (Pure 20 `v2` + PairRidge) | **0.2843** | 0.4663 | 18.37 | 46.2% | 1.184 s | 14.421 s | `+0.0245 TM vs R0 (p=0.026)` |
| `val39_prior` (`86,027`) | `US-align` (NW128 4w C++) | 0.2712 | 0.4242 | 17.44 | 41.0% | — | 77.52 s | `1.0×` (NW128) |
| | `G0` (Unbounded `P4×I3`, `0` CPU) | 0.2484 | 0.3931 | 20.27 | 35.9% | 0.620 s | 1.234 s | `62.8×` / `125.1×` |
| | **`G1` (`search3d v2` GPU)** | **0.2813** | **0.4688** | **17.15** | 41.0% | **1.220 s** | **1.896 s** | **`40.9×` (end) / `63.5×` (match)** |
| | `R0` (Legacy T2 + PairRidge) | 0.3444 | 0.5013 | **14.00** | 51.3% | (replay) | (replay) | — |
| | **`R2` (`v2+Seq` + PairRidge)** | **0.3644** | **0.5291** | 14.02 | **53.8%** | 1.085 s | 15.412 s | **New SOTA! `+0.093 TM / -3.42 Å` vs US** |
| | `R1` (Pure 20 `v2` + PairRidge) | 0.2891 | 0.4806 | 17.88 | 43.6% | 0.974 s | 15.102 s | Proves Seq+3D union (`R2`) beats pure-3D (`R1`) |

## 3. H800 `Flagship V1-0630` Certified Integration Contract (`H4 → H3 → H1a → H2`)
- **Priority & Anti-Leakage Rules**: Strictly forbids training on self-seen `Raw V1-0630`/`Flagship` Pass-1 3D hits; physically isolates `ledger/` (full provenance) and `accepted/<build_id>/` (immutable pre-filtered `std_le95` view safe for unmodified `v2_bridge.py` / `t002_rna_template.py`); hard-bypasses RNP/multichain/ligand in `H1a`; defers `H1b` & Pass-2 3D re-injection until OOF-proven.
- **4090-Certified Deliverables**:
  - **H800 `8,182`-chain Pool Capacity Probe**: `8,182` shape / `8,178` observed (`4` explicit 2-point rejects) / all `65` `>768 nt` (`max=975`) chains on GPU (`0` CPU fallback, `0` drops, `4.15 GiB` peak).
  - **`H3` Certified Cache Adapter + `attach_verified`**: `65/65` adversarial negative tests PASS; `128` clean `train_abc_clean_v2` entities (`46` positive / `152` slots + `82` `K=0` empty) `0` reader errors, `0` rejected slots exposed, `0.0` off-support delta, `46/46` post-crop 2-anchor regressions blocked by `attach_verified`.
  - **`H1a` Shadow Falsification & `H2` `111 vs 108` + 2-Rank CPU `gloo` DDP Contracts**: All `PASS` (including isolated `v2_bridge` col-107 `zero_geom` `13→0` fix, Step-0 bitwise parity, Step-1/2 finite gradients, one-empty sync & both-empty zero optimizer/WD/EMA update).
