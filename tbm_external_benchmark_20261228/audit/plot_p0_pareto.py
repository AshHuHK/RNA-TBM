#!/usr/bin/env python3
"""Generate publication-quality 3-panel P0 POST22_47 Accuracy-vs-Speed Pareto Figure."""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_tbm_benchmark_20261228")
AUDIT = ROOT / "audit"
TRACKB = ROOT / "trackB_external_tbm"

aud = json.loads((AUDIT / "AGY_BENCHMARK_AUDIT_P0.json").read_text())
tb_time = json.loads((TRACKB / "timing_summary.json").read_text())["by_method"]
M = aud["methods"]

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.fontsize": 8.2,
    "figure.dpi": 220,
})

fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.2), gridspec_kw={"width_ratios": [1.15, 1.05, 1.05]})

# ---------------- Panel A: Zero-3D Pure TBM Pareto (ALL47 Rank-1 TM & lDDT vs 4w warm ms/query) ----------------
ax = axes[0]
zero3d = [
    ("ext_nw_fullpool", "NW (full-pool)", tb_time["ext_nw_fullpool"]["warm4"]["median_s"] / 47.0, "#64748b", "o"),
    ("ext_kaggle_sol2", "Kaggle 2nd (sol2)", tb_time["ext_kaggle_sol2"]["warm4"]["median_s"] / 47.0, "#3b82f6", "s"),
    ("ext_blastn_nw", "BLASTN -> NW\n(40/47 hits)", tb_time["ext_blastn_nw"]["warm4"]["median_s"] / 47.0, "#f59e0b", "^"),
    ("ext_rfam_cm_nw_fallback", "Rfam CM + NW", tb_time["ext_rfam_cm_nw_fallback"]["warm4"]["median_s"] / 47.0, "#8b5cf6", "D"),
    ("ext_rnapro_sol1", "RNAPro TBM (sol1)", tb_time["ext_rnapro_sol1"]["warm4"]["median_s"] / 47.0, "#0ea5e9", "P"),
    ("ext_mmseqs2_nw", "MMseqs2 -> NW\n(24/47 hits)", tb_time["ext_mmseqs2_nw"]["warm4"]["median_s"] / 47.0, "#ef4444", "v"),
    ("ours_seqonly_fresh_online", "Ours SeqOnly\n(full online, 0-3D)", 25.4629 / 47.0, "#10b981", "*"),
]

# Plot TM-score (solid) and also annotate lDDT & RMSD
xs_all, ys_all = [], []
for key, label, spq, col, mk in zero3d:
    st = M[key]["strata"]["ALL47"]
    tm = st["r1_tm_allN_mean"]
    lddt = st["r1_lddt_allN_mean"]
    rmsd = st["r1_rmsd_cond_mean"]
    ms = spq * 1000.0
    xs_all.append(ms)
    ys_all.append(tm)
    sz = 230 if key == "ours_seqonly_fresh_online" else 90
    ax.scatter(ms, tm, c=col, marker=mk, s=sz, edgecolors="black", linewidths=0.8, zorder=5)
    dx, dy, ha = 6, 4, "left"
    if key == "ours_seqonly_fresh_online":
        dx, dy, ha = -6, 10, "right"
    elif key == "ext_nw_fullpool":
        dx, dy, ha = 4, 14, "left"
    elif key == "ext_kaggle_sol2":
        dx, dy, ha = 6, -32, "left"
    elif key == "ext_rnapro_sol1":
        dx, dy, ha = 10, -28, "left"
    elif key == "ext_mmseqs2_nw":
        dx, dy, ha = -8, 6, "right"
    elif key == "ext_blastn_nw":
        dx, dy, ha = 10, -10, "left"
    elif key == "ext_rfam_cm_nw_fallback":
        dx, dy, ha = 0, 12, "center"
    ax.annotate(
        f"{label}\nTM {tm:.3f} | lDDT {lddt:.3f} | {rmsd:.1f} Å",
        xy=(ms, tm), xytext=(dx, dy), textcoords="offset points",
        fontsize=7.0, ha=ha, color="#111827",
        arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.7),
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=col, alpha=0.92, lw=0.7),
    )

# Also mark Ours downstream-only search+PairC2F+rerank+write latency (1.257s / 47 = 26.7ms) as hollow star
ours_down_ms = 1.2573 / 47.0 * 1000.0
ours_tm = M["ours_seqonly_fresh_online"]["strata"]["ALL47"]["r1_tm_allN_mean"]
ax.scatter(ours_down_ms, ours_tm, facecolors="none", edgecolors="#10b981", marker="*", s=220, linewidths=1.6, zorder=6)
ax.annotate(
    "", xy=(ours_down_ms, ours_tm), xytext=(25.4629 / 47.0 * 1000.0, ours_tm),
    arrowprops=dict(arrowstyle="->", linestyle="--", color="#10b981", lw=1.2),
)
ax.text(ours_down_ms * 0.25, ours_tm + 0.014, "Downstream search+PairC2F\n(26.7 ms/q; 65% online = Rfam)", fontsize=6.9, color="#047857")

# Draw Pareto frontier through NW -> Rfam+NW -> RNAPro sol1 -> Ours SeqOnly
pareto_pts = sorted([
    (tb_time["ext_nw_fullpool"]["warm4"]["median_s"] / 47.0 * 1000.0, M["ext_nw_fullpool"]["strata"]["ALL47"]["r1_tm_allN_mean"]),
    (tb_time["ext_rfam_cm_nw_fallback"]["warm4"]["median_s"] / 47.0 * 1000.0, M["ext_rfam_cm_nw_fallback"]["strata"]["ALL47"]["r1_tm_allN_mean"]),
    (tb_time["ext_rnapro_sol1"]["warm4"]["median_s"] / 47.0 * 1000.0, M["ext_rnapro_sol1"]["strata"]["ALL47"]["r1_tm_allN_mean"]),
    (25.4629 / 47.0 * 1000.0, ours_tm),
])
ax.plot([p[0] for p in pareto_pts], [p[1] for p in pareto_pts], "--", color="#111827", alpha=0.45, lw=1.1, label="Zero-3D Pareto frontier")

ax.set_xscale("log")
ax.set_xlim(4.5, 950)
ax.set_ylim(0.165, 0.348)
ax.set_xlabel("4-Worker Warm Batch Latency (ms / query, log scale)")
ax.set_ylabel("All-47 Rank-1 Fixed-Correspondence TM-score ↑")
ax.set_title("A. Zero-3D Pure TBM: Accuracy vs Speed (POST22_47)")
ax.grid(True, which="both", alpha=0.25)

# ---------------- Panel B: Strictly Novel Single-Chain RNAs (NOV17, n=17) ----------------
ax = axes[1]
nov_methods = [
    ("ext_blastn_nw", "BLASTN->NW\n(13/17)", "#f59e0b"),
    ("ext_nw_fullpool", "Full-Pool NW", "#64748b"),
    ("ext_kaggle_sol2", "Kaggle sol2", "#3b82f6"),
    ("ext_rnapro_sol1", "RNAPro sol1", "#0ea5e9"),
    ("ext_rfam_cm_nw_fallback", "Rfam+NW", "#8b5cf6"),
    ("ours_seqonly_fresh_online", "Ours SeqOnly\n(Zero-3D)", "#10b981"),
    ("ours_search3d_gpu_fullpool", "Ours search3d\n(GPU 3D)", "#14b8a6"),
    ("ext_usalign_fullpool", "US-align\n(Full 3D)", "#6366f1"),
    ("ours_t5b_reranker_3d", "Ours T5b\nReranker 3D", "#059669"),
]
y_pos = np.arange(len(nov_methods))
lddts = [M[k]["strata"]["SC_STRICTLY_NOVEL_17"]["r1_lddt_allN_mean"] for k, _, _ in nov_methods]
rmsds = [M[k]["strata"]["SC_STRICTLY_NOVEL_17"]["r1_rmsd_cond_mean"] for k, _, _ in nov_methods]
cols = [c for _, _, c in nov_methods]
bars = ax.barh(y_pos, lddts, color=cols, alpha=0.88, edgecolor="black", linewidth=0.6)
ax.set_yticks(y_pos)
ax.set_yticklabels([lbl for _, lbl, _ in nov_methods], fontsize=8.0)
ax.set_xlim(0, 0.88)
ax.set_xlabel("Rank-1 C1' lDDT (All-17, empty=0) ↑")
ax.set_title("B. Strictly Novel Single-Chain (NOV17, n=17)")
ax.grid(True, axis="x", alpha=0.25)
for i, (bar, lval, rval) in enumerate(zip(bars, lddts, rmsds)):
    ax.text(lval + 0.012, bar.get_y() + bar.get_height() / 2.0, f"{lval:.3f} ({rval:.1f} Å)", va="center", fontsize=7.5)
ax.axhline(5.5, color="#374151", linestyle=":", lw=1.0)
ax.text(0.86, 5.65, "↑ Predicted-3D (Tier G)", ha="right", va="bottom", fontsize=7.0, color="#374151", style="italic")
ax.text(0.86, 5.32, "↓ Zero-3D TBM (Tier S/F)", ha="right", va="top", fontsize=7.0, color="#374151", style="italic")

# ---------------- Panel C: Tier G 3D Search Speed vs Accuracy (Same Protenix v0.5.0 Queries) ----------------
ax = axes[2]
tier_g = [
    ("ours_search3d_gpu_fullpool", "Ours GPU search3d\n(76,417 pairs, legal-xfer)", 0.6085, "#14b8a6", "*", 240),
    ("ext_usalign_screen6016", "US-align 4w\n(6,016 screened pairs)", tb_time["ext_usalign_screen6016"]["warm4"]["median_s"], "#f59e0b", "s", 100),
    ("ext_usalign_fullpool", "US-align 4w\n(76,417 full legal pool)", tb_time["ext_usalign_fullpool"]["warm4"]["median_s"], "#6366f1", "D", 100),
    ("ext_usalign_fullpool_1w", "US-align 1w\n(76,417 full legal pool)", tb_time["ext_usalign_fullpool"]["warm1"]["median_s"], "#94a3b8", "o", 80),
]
for key, label, wall_s, col, mk, sz in tier_g:
    mkey = "ext_usalign_fullpool" if key == "ext_usalign_fullpool_1w" else key
    st = M[mkey]["strata"]["ALL47"]
    tm = st["r1_tm_allN_mean"]
    rmsd = st["r1_rmsd_cond_mean"]
    ax.scatter(wall_s, tm, c=col, marker=mk, s=sz, edgecolors="black", linewidths=0.8, zorder=5)
    dx, dy, ha = 6, 4, "left"
    if key == "ours_search3d_gpu_fullpool":
        dx, dy, ha = -2, 16, "left"
    elif key == "ext_usalign_screen6016":
        dx, dy, ha = 0, -34, "center"
    elif key == "ext_usalign_fullpool":
        dx, dy, ha = -4, 18, "center"
    elif key == "ext_usalign_fullpool_1w":
        dx, dy, ha = 4, -34, "right"
    ax.annotate(
        f"{label}\n{wall_s:.2f} s | TM {tm:.3f} | {rmsd:.2f} Å",
        xy=(wall_s, tm), xytext=(dx, dy), textcoords="offset points",
        fontsize=6.9, ha=ha, color="#111827",
        arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.7),
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=col, alpha=0.92, lw=0.7),
    )

# Horizontal reference lines for Ours T5b Reranker 3D and Protenix v0.5.0 direct
t5b_tm = M["ours_t5b_reranker_3d"]["strata"]["ALL47"]["r1_tm_allN_mean"]
v05_tm = M["protenix_v05_direct"]["strata"]["ALL47"]["r1_tm_allN_mean"]
ax.axhline(t5b_tm, color="#059669", linestyle="-.", lw=1.4, label=f"Ours T5b Reranker 3D (TM {t5b_tm:.3f}, 8.18 Å, lDDT 0.653)")
ax.axhline(v05_tm, color="#dc2626", linestyle=":", lw=1.3, label=f"Protenix v0.5.0 direct (TM {v05_tm:.3f}, 8.74 Å, 521 s)")

# Annotate 62.9x speedup arrow
ax.annotate(
    "", xy=(0.6085, 0.308), xytext=(tb_time["ext_usalign_fullpool"]["warm4"]["median_s"], 0.308),
    arrowprops=dict(arrowstyle="<->", color="#0f766e", lw=1.5),
)
ax.text(4.8, 0.3055, "62.9x faster than 4w US-align\n(257x vs 1w; ΔTM=-0.0056, p=0.57)", ha="center", va="top", fontsize=7.3, color="#0f766e", fontweight="bold")

ax.set_xscale("log")
ax.set_xlim(0.35, 350)
ax.set_ylim(0.286, 0.372)
ax.set_xlabel("3D Template Search Wall Time for 47 Queries (s, log scale)\n(excl. shared Protenix v0.5.0 query prediction: 521 s)")
ax.set_ylabel("All-47 Rank-1 Fixed-Correspondence TM-score ↑")
ax.set_title("C. Tier G 3D Search: GPU search3d vs US-align")
ax.legend(loc="lower right", framealpha=0.92, fontsize=7.3)
ax.grid(True, which="both", alpha=0.25)

plt.tight_layout()
fig.savefig(AUDIT / "POST22_47_BENCHMARK_PARETO_P0.png", dpi=220, bbox_inches="tight")
fig.savefig(AUDIT / "POST22_47_BENCHMARK_PARETO_P0.pdf", bbox_inches="tight")
print("Saved Pareto figures OK")