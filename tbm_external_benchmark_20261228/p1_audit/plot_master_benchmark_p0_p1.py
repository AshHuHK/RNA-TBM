#!/usr/bin/env python3
"""Generate publication-quality 4-panel Master Figure covering ALL THREE benchmarks (POST22_47, val39_cut2021, val39_prior)."""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_tbm_benchmark_20261228")
P0 = json.loads((ROOT / "audit/AGY_BENCHMARK_AUDIT_P0.json").read_text())
P1 = json.loads((ROOT / "p1_audit/AGY_BENCHMARK_AUDIT_P1.json").read_text())
TB0 = json.loads((ROOT / "trackB_external_tbm/timing_summary.json").read_text())["by_method"]
TB1 = json.loads((ROOT / "p1_trackB_val39_external/timing_summary_p1.json").read_text())

plt.rcParams.update({
    "font.size": 9.2,
    "axes.titlesize": 10.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "legend.fontsize": 7.8,
    "figure.dpi": 220,
})

fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.8))

# ==================== Panel A: POST22_47 Zero-3D Pareto (incl. P1 Fast Offline-Rfam 2.35x Leap!) ====================
ax = axes[0, 0]
m0 = P0["methods"]
p22_pts = [
    ("ext_nw_fullpool", "Full-Pool NW", TB0["ext_nw_fullpool"]["warm4"]["median_s"] / 47.0 * 1000, m0["ext_nw_fullpool"]["strata"]["ALL47"], "#64748b", "o", (6, 10), "left"),
    ("ext_nhmmer_nw", "nhmmer->NW (14/47)", 0.431 / 47.0 * 1000, P1["panels"]["post22_47"]["ext_nhmmer_nw"]["strata"]["ALL47"], "#a855f7", "X", (6, -6), "left"),
    ("ext_kaggle_sol2", "Kaggle 2nd (sol2)", TB0["ext_kaggle_sol2"]["warm4"]["median_s"] / 47.0 * 1000, m0["ext_kaggle_sol2"]["strata"]["ALL47"], "#3b82f6", "s", (6, -26), "left"),
    ("ext_blastn_nw", "BLASTN->NW (40/47)", TB0["ext_blastn_nw"]["warm4"]["median_s"] / 47.0 * 1000, m0["ext_blastn_nw"]["strata"]["ALL47"], "#f59e0b", "^", (8, -6), "left"),
    ("ext_rfam_cm_nw_fallback", "Rfam+NW", TB0["ext_rfam_cm_nw_fallback"]["warm4"]["median_s"] / 47.0 * 1000, m0["ext_rfam_cm_nw_fallback"]["strata"]["ALL47"], "#8b5cf6", "D", (0, 12), "center"),
    ("ext_rnapro_sol1", "RNAPro TBM (sol1)", TB0["ext_rnapro_sol1"]["warm4"]["median_s"] / 47.0 * 1000, m0["ext_rnapro_sol1"]["strata"]["ALL47"], "#0ea5e9", "P", (6, -26), "left"),
    ("ext_mmseqs2_nw", "MMseqs2->NW (24/47)", TB0["ext_mmseqs2_nw"]["warm4"]["median_s"] / 47.0 * 1000, m0["ext_mmseqs2_nw"]["strata"]["ALL47"], "#ef4444", "v", (-6, 8), "right"),
    ("ours_seqonly_fresh_online", "Ours SeqOnly P0\n(online cmsearch)", 25.463 / 47.0 * 1000, m0["ours_seqonly_fresh_online"]["strata"]["ALL47"], "#6ee7b7", "*", (-4, -36), "right"),
    ("ours_seqonly_fast_offline_rfam", "Ours SeqOnly P1\n(Zero-3D, 0-bit diff)", 10.835 / 47.0 * 1000, P1["panels"]["post22_47"]["ours_seqonly_fast_offline_rfam"]["strata"]["ALL47"], "#059669", "*", (-6, 14), "right"),
]
for key, lbl, ms, st, col, mk, ofs, ha in p22_pts:
    tm, lddt, rmsd = st["r1_tm_allN_mean"], st["r1_lddt_allN_mean"], st["r1_rmsd_cond_mean"]
    sz = 240 if "ours_seqonly" in key else 85
    ax.scatter(ms, tm, c=col, marker=mk, s=sz, edgecolors="black", linewidths=0.8, zorder=5)
    ax.annotate(
        f"{lbl}\nTM {tm:.3f} | lDDT {lddt:.3f} | {rmsd:.1f} Å",
        xy=(ms, tm), xytext=ofs, textcoords="offset points",
        fontsize=6.8, ha=ha, color="#111827",
        arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.7),
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=col, alpha=0.92, lw=0.7),
    )
# Arrow showing P0 -> P1 2.35x speedup (0 bit diff)
ax.annotate(
    "", xy=(10.835 / 47.0 * 1000, 0.3097), xytext=(25.463 / 47.0 * 1000, 0.3097),
    arrowprops=dict(arrowstyle="->", color="#059669", lw=2.0),
)
ax.text(350, 0.314, "2.35× faster\n(P95: 6.29→0.73 s)", ha="center", va="bottom", fontsize=7.2, color="#047857", fontweight="bold")
ax.set_xscale("log")
ax.set_xlim(4.5, 950)
ax.set_ylim(0.115, 0.348)
ax.set_xlabel("4-Worker Warm Batch Latency (ms / query, log scale)")
ax.set_ylabel("All-47 Rank-1 Fixed-Correspondence TM-score ↑")
ax.set_title("A. POST22_47 (n=47): Zero-3D Pure TBM Pareto + P1 Speed Leap")
ax.grid(True, which="both", alpha=0.25)

# ==================== Panel B: val39_cut2021 Zero-3D Pareto (n=39, 0 exact seqs!) ====================
ax = axes[0, 1]
vc = P1["panels"]["val39_cut2021"]
vc_pts = [
    ("ext_nw_fullpool", "Full-Pool NW", 0.528 / 39.0 * 1000, vc["ext_nw_fullpool"]["strata"]["ALL39"], "#64748b", "o", (8, 12), "left"),
    ("ext_nhmmer_nw", "nhmmer->NW (5/39)", 0.336 / 39.0 * 1000, vc["ext_nhmmer_nw"]["strata"]["ALL39"], "#a855f7", "X", (8, -6), "left"),
    ("ext_blastn_nw", "BLASTN->NW (23/39)", 1.135 / 39.0 * 1000, vc["ext_blastn_nw"]["strata"]["ALL39"], "#f59e0b", "^", (8, -6), "left"),
    ("ext_kaggle_sol2", "Kaggle 2nd (sol2)", 1.314 / 39.0 * 1000, vc["ext_kaggle_sol2"]["strata"]["ALL39"], "#3b82f6", "s", (0, -28), "center"),
    ("ext_rfam_cm_nw_fallback", "Rfam+NW (4/39 fam)", 4.182 / 39.0 * 1000, vc["ext_rfam_cm_nw_fallback"]["strata"]["ALL39"], "#8b5cf6", "D", (0, 14), "center"),
    ("ext_rnapro_sol1", "RNAPro TBM (sol1)", 4.915 / 39.0 * 1000, vc["ext_rnapro_sol1"]["strata"]["ALL39"], "#0ea5e9", "P", (8, -22), "left"),
    ("ext_mmseqs2_nw", "MMseqs2->NW (14/39)", 5.702 / 39.0 * 1000, vc["ext_mmseqs2_nw"]["strata"]["ALL39"], "#ef4444", "v", (8, -6), "left"),
    ("ours_seqonly_val39_cut2021", "Ours SeqOnly\n(Zero-3D, all p≤0.01)", 18.894 / 39.0 * 1000, vc["ours_seqonly_val39_cut2021"]["strata"]["ALL39"], "#059669", "*", (-8, 6), "right"),
]
for key, lbl, ms, st, col, mk, ofs, ha in vc_pts:
    tm, lddt, rmsd = st["r1_tm_allN_mean"], st["r1_lddt_allN_mean"], st["r1_rmsd_cond_mean"]
    sz = 240 if "ours_seqonly" in key else 85
    ax.scatter(ms, tm, c=col, marker=mk, s=sz, edgecolors="black", linewidths=0.8, zorder=5)
    ax.annotate(
        f"{lbl}\nTM {tm:.3f} | lDDT {lddt:.3f} | {rmsd:.1f} Å",
        xy=(ms, tm), xytext=ofs, textcoords="offset points",
        fontsize=6.8, ha=ha, color="#111827",
        arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.7),
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=col, alpha=0.92, lw=0.7),
    )
ax.set_xscale("log")
ax.set_xlim(5.5, 950)
ax.set_ylim(0.04, 0.258)
ax.set_xlabel("4-Worker Warm Batch Latency (ms / query, log scale)")
ax.set_ylabel("All-39 Rank-1 Fixed-Correspondence TM-score ↑")
ax.set_title("B. val39 cut2021 (n=39, 0 exact seqs): Zero-3D Pure TBM Pareto")
ax.grid(True, which="both", alpha=0.25)

# ==================== Panel C: Three-Panel Cross-Benchmark Accuracy (All-N Rank-1 TM & RMSD) ====================
ax = axes[1, 0]
vp = P1["panels"]["val39_prior"]
methods_cmp = [
    ("BLASTN->NW", [m0["ext_blastn_nw"]["strata"]["ALL47"]["r1_tm_allN_mean"], vc["ext_blastn_nw"]["strata"]["ALL39"]["r1_tm_allN_mean"], vp["ext_blastn_nw"]["strata"]["ALL39"]["r1_tm_allN_mean"]], "#f59e0b"),
    ("Kaggle sol2", [m0["ext_kaggle_sol2"]["strata"]["ALL47"]["r1_tm_allN_mean"], vc["ext_kaggle_sol2"]["strata"]["ALL39"]["r1_tm_allN_mean"], vp["ext_kaggle_sol2"]["strata"]["ALL39"]["r1_tm_allN_mean"]], "#3b82f6"),
    ("RNAPro sol1", [m0["ext_rnapro_sol1"]["strata"]["ALL47"]["r1_tm_allN_mean"], vc["ext_rnapro_sol1"]["strata"]["ALL39"]["r1_tm_allN_mean"], vp["ext_rnapro_sol1"]["strata"]["ALL39"]["r1_tm_allN_mean"]], "#0ea5e9"),
    ("Full-Pool NW", [m0["ext_nw_fullpool"]["strata"]["ALL47"]["r1_tm_allN_mean"], vc["ext_nw_fullpool"]["strata"]["ALL39"]["r1_tm_allN_mean"], vp["ext_nw_fullpool"]["strata"]["ALL39"]["r1_tm_allN_mean"]], "#64748b"),
    ("Ours SeqOnly (0-3D)", [m0["ours_seqonly_fresh_online"]["strata"]["ALL47"]["r1_tm_allN_mean"], vc["ours_seqonly_val39_cut2021"]["strata"]["ALL39"]["r1_tm_allN_mean"], vp["ours_seqonly_val39_prior"]["strata"]["ALL39"]["r1_tm_allN_mean"]], "#10b981"),
    ("US-align (Tier G)", [m0["ext_usalign_fullpool"]["strata"]["ALL47"]["r1_tm_allN_mean"], vc["ext_usalign_val39_cut2021"]["strata"]["ALL39"]["r1_tm_allN_mean"], vp["ext_usalign_val39_prior"]["strata"]["ALL39"]["r1_tm_allN_mean"]], "#6366f1"),
    ("Ours Reranker (3D)", [m0["ours_t5b_reranker_3d"]["strata"]["ALL47"]["r1_tm_allN_mean"], vc["ours_t5b_reranker_3d_val39_cut2021"]["strata"]["ALL39"]["r1_tm_allN_mean"], vp["ours_t3_reranker_3d_val39_prior"]["strata"]["ALL39"]["r1_tm_allN_mean"]], "#047857"),
    ("Protenix v0.5 direct", [m0["protenix_v05_direct"]["strata"]["ALL47"]["r1_tm_allN_mean"], vc["protenix_v05_direct_val39"]["strata"]["ALL39"]["r1_tm_allN_mean"], vp["protenix_v05_direct_val39"]["strata"]["ALL39"]["r1_tm_allN_mean"]], "#dc2626"),
]
x = np.arange(3)
w = 0.095
for i, (lbl, vals, col) in enumerate(methods_cmp):
    offs = (i - (len(methods_cmp) - 1) / 2.0) * w
    bars = ax.bar(x + offs, vals, width=w * 0.92, label=lbl, color=col, edgecolor="black", linewidth=0.5, alpha=0.90)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2.0, v + 0.005, f"{v:.2f}", ha="center", va="bottom", fontsize=6.2, rotation=90)
ax.set_xticks(x)
ax.set_xticklabels(["POST22_47 × 4,966\n(<=2021-09-30)", "val39 × 4,966\n(cut2021, 0 exact)", "val39 × 7,925\n(prior, 0 exact)"])
ax.set_ylim(0, 0.43)
ax.set_ylabel("All-N Rank-1 Fixed-Correspondence TM-score ↑")
ax.set_title("C. Three-Panel Cross-Benchmark Summary (86 Post-2021 RNAs)")
ax.legend(ncol=2, loc="upper left", fontsize=7.0, framealpha=0.92)
ax.grid(True, axis="y", alpha=0.25)

# ==================== Panel D: Full-Pool 3D Search Speedup (GPU search3d vs C++ US-align) + NW20 Ablation ====================
ax = axes[1, 1]
panels_3d = ["POST22_47\n(76,417 pairs,\n≤146 nt)", "val39 cut2021\n(54,730 pairs,\n≤730 nt)", "val39 prior\n(86,027 pairs,\n≤730 nt)"]
gpu_s = [0.609, 1.708, 2.677]
us_scr_s = [4.075, 58.172, 77.520]
us_full_s = [38.299, 3389.46, 5595.34]  # POST22 measured full; val39 pilot-extrapolated full
x3 = np.arange(3)
bw = 0.25
b1 = ax.bar(x3 - bw, gpu_s, width=bw, label="Ours GPU search3d (100% full legal pool, 0 dropped)", color="#059669", edgecolor="black", lw=0.6)
b2 = ax.bar(x3, us_scr_s, width=bw, label="US-align 4w (Top-128 screened: 6k / 4.9k / 5.0k pairs)", color="#f59e0b", edgecolor="black", lw=0.6)
b3 = ax.bar(x3 + bw, us_full_s, width=bw, label="US-align 4w full legal pool (POST22 meas; val39 pilot extrap)", color="#6366f1", edgecolor="black", lw=0.6, hatch="//", alpha=0.85)

for bar, v in zip(b1, gpu_s):
    ax.text(bar.get_x() + bar.get_width()/2, v * 1.18, f"{v:.2f}s", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#047857")
for bar, v in zip(b2, us_scr_s):
    ax.text(bar.get_x() + bar.get_width()/2, v * 1.18, f"{v:.1f}s", ha="center", va="bottom", fontsize=7.4, color="#b45309")
for i, (bar, v) in enumerate(zip(b3, us_full_s)):
    ratio = v / gpu_s[i]
    tag = f"{v:.0f}s\n({ratio:.0f}×)" if i > 0 else f"{v:.1f}s\n({ratio:.1f}×)"
    ax.text(bar.get_x() + bar.get_width()/2, v * 1.18, tag, ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#4338ca")

ax.set_yscale("log")
ax.set_ylim(0.25, 22000)
ax.set_xticks(x3)
ax.set_xticklabels(panels_3d)
ax.set_ylabel("3D Template Search Wall Time (seconds, log scale)\n(excl. shared Protenix v0.5.0 prediction)")
ax.set_title("D. Full-Pool 3D Search Speed: GPU search3d vs 4w C++ US-align")
ax.legend(loc="upper left", fontsize=7.2, framealpha=0.92)
ax.grid(True, which="both", axis="y", alpha=0.25)

plt.tight_layout()
fig.savefig(ROOT / "p1_audit/MASTER_BENCHMARK_PARETO_P0_P1.png", dpi=220, bbox_inches="tight")
fig.savefig(ROOT / "p1_audit/MASTER_BENCHMARK_PARETO_P0_P1.pdf", bbox_inches="tight")
print("Saved MASTER_BENCHMARK_PARETO_P0_P1 OK")