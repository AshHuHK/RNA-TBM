#!/usr/bin/env python3
"""Generate publication-grade 2x2 summary figure for P0 Unbounded Two-Stage GPU search3d v2."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

AUDIT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_tbm_p0_search3d_v2_20261229/audit")
data = json.loads((AUDIT / "AGY_P0_SEARCH3D_V2_AUDIT.json").read_text())

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
})

fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), constrained_layout=True)

panels = [
    ("post22_47", "post22", "ALL47", "POST22_47 (47 RNAs × 4,966)\nFull-Pool US-align = 38.30 s",
     {"US": (0.3331, 0.6017, 9.34, 38.30), "R0": (0.3509, 0.6529, 8.18, None), "V05": (0.3597, 0.6747, 8.74, None)}),
    ("val39_cut2021", "val39_cut2021", "ALL39", "val39 cut2021 (39 RNAs × 4,966, 0 exact)\nNW128 US-align = 58.17 s",
     {"US": (0.2612, 0.4092, 18.57, 58.17), "R0": (0.2598, 0.4406, 17.91, None), "V05": (0.3171, 0.5947, 17.21, None)}),
    ("val39_prior", "val39_prior", "ALL39", "val39 prior (39 RNAs × 7,925, 0 exact)\nNW128 US-align = 77.52 s",
     {"US": (0.2712, 0.4242, 17.44, 77.52), "R0": (0.3444, 0.5013, 14.00, None), "V05": (0.3171, 0.5947, 17.21, None)}),
]

ts = data["timings_summary"]

for ax, (pname, praw, topk, title, refs) in zip(axes, panels):
    pdict = data["panels"][pname]
    methods = [
        ("US-align\n(4w C++)", refs["US"][0], refs["US"][1], refs["US"][2], "#6b7280", "o"),
        ("G0\n(Old P4×I3\nUnbounded)", pdict["G0"]["strata"][topk]["r1_tm_allN_mean"], pdict["G0"]["strata"][topk]["r1_lddt_allN_mean"], pdict["G0"]["strata"][topk]["r1_rmsd_cond_mean"], "#9ca3af", "s"),
        ("G1\n(NEW v2\nPure GPU)", pdict["G1"]["strata"][topk]["r1_tm_allN_mean"], pdict["G1"]["strata"][topk]["r1_lddt_allN_mean"], pdict["G1"]["strata"][topk]["r1_rmsd_cond_mean"], "#2563eb", "D"),
        ("R0\n(Legacy T2\n+PairRidge)", refs["R0"][0], refs["R0"][1], refs["R0"][2], "#f59e0b", "^"),
        ("R2\n(NEW v2\n+PairRidge)", pdict["R2"]["strata"][topk]["r1_tm_allN_mean"], pdict["R2"]["strata"][topk]["r1_lddt_allN_mean"], pdict["R2"]["strata"][topk]["r1_rmsd_cond_mean"], "#dc2626", "*"),
    ]
    x = np.arange(len(methods))
    w = 0.36
    tms = [m[1] for m in methods]
    lddts = [m[2] for m in methods]
    rmsds = [m[3] for m in methods]
    cols = [m[4] for m in methods]

    b1 = ax.bar(x - w/2, tms, width=w, color=cols, alpha=0.92, edgecolor="black", linewidth=0.6, label="Top-1 TM")
    b2 = ax.bar(x + w/2, lddts, width=w, color=cols, alpha=0.42, edgecolor="black", linewidth=0.6, hatch="//", label="Top-1 lDDT")

    for i, (tm, ld, rm) in enumerate(zip(tms, lddts, rmsds)):
        ax.text(i - w/2, tm + 0.012, f"{tm:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold" if i in (2, 4) else "normal")
        ax.text(i + w/2, ld + 0.012, f"{ld:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold" if i in (2, 4) else "normal")
        ax.text(i, 0.025, f"{rm:.1f}Å", ha="center", va="bottom", fontsize=7.5, color="white" if i in (0, 2, 4) else "#111827", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="#111827" if i in (0, 2, 4) else "#f3f4f6", edgecolor="none", alpha=0.82))

    # Add speed badge for G1
    g1_t = ts[f"{praw}__G1__4w__warm"]
    ax.text(0.02, 0.96,
            f"G1 4w warm: {g1_t['matcher_s_median']:.2f}s match ({g1_t['speedup_vs_us_matcher']:.1f}×)\n"
            f"End-to-disk: {g1_t['wall_s_median']:.2f}s ({g1_t['speedup_vs_us_end_to_disk']:.1f}× vs US)",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#eff6ff", edgecolor="#2563eb", alpha=0.95))

    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in methods], fontsize=8)
    ax.set_ylim(0, max(lddts) + 0.14)
    ax.set_title(title, fontweight="bold")
    if ax is axes[0]:
        ax.set_ylabel("All-N Top-1 Score (Solid: TM · Hatched: lDDT)")

axes[0].legend(loc="upper right", fontsize=8, frameon=True)
fig.suptitle("P0 Unbounded Two-Stage GPU search3d v2 (Free-End OPEN=0.6 + 4-Step IRLS) — Zero-Leakage 3-Panel Benchmark",
             fontsize=11.5, fontweight="bold")
fig.savefig(AUDIT / "P0_SEARCH3D_V2_UPGRADE_PARETO.png", dpi=220)
fig.savefig(AUDIT / "P0_SEARCH3D_V2_UPGRADE_PARETO.pdf")
print("Saved Pareto figure OK")
