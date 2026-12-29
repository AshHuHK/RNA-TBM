#!/usr/bin/env python3
"""AGY Independent Sealed-GT Scorer & Global Auditor for P0 Unbounded Two-Stage GPU search3d v2 + H800 Adapter."""
from __future__ import annotations

import json
import math
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

if int(np.__version__.split(".")[0]) < 2:
    sys.modules["numpy._core.numeric"] = np.core.numeric
    sys.modules["numpy._core.multiarray"] = np.core.multiarray

BASE = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
U_SCRIPTS = BASE / "work_tbm_upperbound_20261225/scripts"
BENCH = BASE / "work_tbm_benchmark_20261228"
P0_AUDIT = BENCH / "audit"
P1_AUDIT = BENCH / "p1_audit"
WORK = BASE / "work_tbm_p0_search3d_v2_20261229"
AUDIT = WORK / "audit"
C1 = WORK / "codex1_gpu0_search3d_v2"
C2 = WORK / "codex2_gpu1_audit_and_h800"

sys.path.insert(0, str(U_SCRIPTS))
sys.path.insert(0, str(P0_AUDIT))
sys.path.insert(0, str(P1_AUDIT))
import shared_eval_contract as C  # noqa: E402
from score_post22_benchmark import verify_sha256_manifest  # noqa: E402
from score_p1_benchmark import score_panel_bundle  # noqa: E402


def verify_relative_sha_manifest(manifest_path: Path, base_dir: Path) -> dict[str, Any]:
    lines = [l.strip() for l in manifest_path.read_text().splitlines() if l.strip()]
    checked = 0
    mismatches = []
    for line in lines:
        expected, rel = line.split("  ", 1)
        rel_clean = rel.lstrip("./")
        p = Path(rel) if rel.startswith("/") else (base_dir / rel_clean)
        if not p.is_file():
            mismatches.append(f"MISSING: {rel}")
            continue
        actual = C.sha256_file(p)
        checked += 1
        if actual != expected:
            mismatches.append(f"MISMATCH: {rel}")
    return {"manifest": str(manifest_path), "checked": checked, "expected": len(lines), "mismatches": mismatches, "ok": len(mismatches) == 0 and checked == len(lines)}


def audit_locks(lock_jsonl: Path) -> dict[str, Any]:
    windows = []
    for idx, line in enumerate(lock_jsonl.read_text().splitlines()):
        if not line.strip():
            continue
        rec = json.loads(line)
        s_str = rec.get("start") or rec.get("begin") or rec.get("acquired_utc") or rec.get("start_utc")
        e_str = rec.get("end") or rec.get("released_utc") or rec.get("end_utc")
        s = datetime.fromisoformat(s_str)
        e = datetime.fromisoformat(e_str)
        assert e >= s, f"Invalid lock window #{idx}: {s} > {e}"
        windows.append({
            "stage": rec.get("stage", rec.get("label", f"w{idx}")),
            "start": s_str,
            "end": e_str,
            "start_ts": s.timestamp(),
            "end_ts": e.timestamp(),
            "duration_s": round(e.timestamp() - s.timestamp(), 3),
        })
    windows.sort(key=lambda w: (w["start_ts"], w["end_ts"]))
    overlaps = []
    for i in range(1, len(windows)):
        gap = windows[i]["start_ts"] - windows[i - 1]["end_ts"]
        if gap < 0:
            overlaps.append({"prev": windows[i - 1]["stage"], "cur": windows[i]["stage"], "overlap_s": round(-gap, 6)})
    return {"n_windows": len(windows), "overlaps": overlaps, "windows": windows, "ok": len(overlaps) == 0 and len(windows) > 0}


def paired_cluster_bootstrap_20k(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    metric: str,
    *,
    n_boot: int = 20000,
    seed: int = 20261229,
    censor_fail: float | None = None,
) -> dict[str, Any]:
    """20,000-resample PDB-cluster paired bootstrap (delta = A - B).
    Fixed cluster ordering + fixed seed ensures identical cluster draws across val39 cut2021 & prior!
    """
    map_a = {r["tid"]: r for r in rows_a}
    map_b = {r["tid"]: r for r in rows_b}
    tids = sorted(set(map_a) & set(map_b))

    def get_val(r: dict[str, Any]) -> float | None:
        if metric == "r1_succ_le10A":
            return 1.0 if (r["r1_valid_hit"] and r["r1_rmsd_3bead"] is not None and r["r1_rmsd_3bead"] <= 10.0) else 0.0
        v = r.get(metric)
        if v is None:
            return censor_fail
        return float(v)

    by_cluster: dict[str, list[float]] = {}
    diffs_all = []
    for tid in tids:
        va = get_val(map_a[tid])
        vb = get_val(map_b[tid])
        if va is None or vb is None:
            continue
        d = va - vb
        diffs_all.append(d)
        by_cluster.setdefault(map_a[tid]["pdb_id"], []).append(d)

    clusters = sorted(by_cluster.keys())
    n_q = len(diffs_all)
    n_c = len(clusters)
    if n_q == 0 or n_c == 0:
        return {"n_queries": 0, "n_clusters": 0}

    c_sums = np.array([sum(by_cluster[c]) for c in clusters], dtype=np.float64)
    c_cnts = np.array([len(by_cluster[c]) for c in clusters], dtype=np.float64)
    point = float(c_sums.sum() / c_cnts.sum())

    rng = np.random.default_rng(seed)
    # Chunked vectorized draw for speed & low RAM
    boot = np.empty(n_boot, dtype=np.float64)
    step = 2000
    for i0 in range(0, n_boot, step):
        k = min(step, n_boot - i0)
        idx = rng.integers(0, n_c, size=(k, n_c))
        num = c_sums[idx].sum(axis=1)
        den = c_cnts[idx].sum(axis=1)
        boot[i0 : i0 + k] = num / den

    ci95_lo, ci95_hi = float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))
    lcb95 = float(np.quantile(boot, 0.05))
    ucb95 = float(np.quantile(boot, 0.95))
    p_le0 = float(np.mean(boot <= 0.0))
    p_ge0 = float(np.mean(boot >= 0.0))
    p_two = float(min(1.0, 2.0 * min(p_le0, p_ge0)))
    wins = int(sum(1 for d in diffs_all if d > 1e-12))
    losses = int(sum(1 for d in diffs_all if d < -1e-12))
    ties = n_q - wins - losses
    return {
        "n_queries": n_q,
        "n_clusters": n_c,
        "delta": round(point, 5),
        "ci95": [round(ci95_lo, 5), round(ci95_hi, 5)],
        "lcb95_1s": round(lcb95, 5),
        "ucb95_1s": round(ucb95, 5),
        "p_two_sided": round(p_two, 5),
        "wins": wins,
        "losses": losses,
        "ties": ties,
    }


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    out = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, (m - rank) * pvals[idx])
        running = max(running, adj)
        out[idx] = round(running, 5)
    return out


def main() -> None:
    # 1. Verify ALL SHA-256 manifests across AGY, Codex #1, and Codex #2
    sha_audits = {
        "agy_frozen_inputs": verify_relative_sha_manifest(AUDIT / "P0_V2_FROZEN_INPUTS.sha256", AUDIT),
        "c1_wave1a": verify_relative_sha_manifest(C1 / "WAVE1A_CODEX1.sha256", C1),
        "c1_wave1b": verify_relative_sha_manifest(C1 / "WAVE1B_CODEX1.sha256", C1),
        "c1_wave1ca": verify_relative_sha_manifest(C1 / "WAVE1CA_CODEX1.sha256", C1),
        "c1_wave1cb": verify_relative_sha_manifest(C1 / "WAVE1CB_CODEX1.sha256", C1),
        "c2_wave1a": verify_relative_sha_manifest(C2 / "WAVE1A_CODEX2.sha256", C2),
        "c2_wave1b": verify_relative_sha_manifest(C2 / "WAVE1B_CODEX2.sha256", C2),
        "c2_wave1c": verify_relative_sha_manifest(C2 / "WAVE1C_CODEX2.sha256", C2),
    }
    total_sha_checked = sum(v["checked"] for v in sha_audits.values())
    all_sha_ok = all(v["ok"] for v in sha_audits.values())

    # 2. Audit TIMING_LOCK windows
    locks = audit_locks(C1 / "wave1cb/locks_p0_v2.jsonl")

    # 3. Load frozen sealed GT & legal pools & USalign binary
    gt_p22 = {r["tid"]: r for r in pickle.loads((P0_AUDIT / "post22_47_gt_sealed.pkl").read_bytes())}
    gt_v39 = {r["tid"]: r for r in pickle.loads((P1_AUDIT / "val39_gt_sealed.pkl").read_bytes())}
    legal_p22 = json.loads((P0_AUDIT / "frozen_inputs/legal_rows_by_query.json").read_text())["queries"]
    legal_v39_cut = json.loads((P1_AUDIT / "frozen_inputs/legal_rows_val39_cut2021.json").read_text())["queries"]
    legal_v39_prior = json.loads((P1_AUDIT / "frozen_inputs/legal_rows_val39_prior.json").read_text())["queries"]
    meta_cut = {m["row_id"]: m for m in json.loads((P0_AUDIT / "frozen_inputs/templates_le2021_4966_meta.json").read_text())}
    meta_prior = {m["row_id"]: m for m in json.loads((P1_AUDIT / "frozen_inputs/templates_prior_7925_meta.json").read_text())}
    us_bin = BENCH / "trackB_external_tbm/third_party/USalign/USalign"
    assert us_bin.is_file()

    panel_cfg = {
        "post22": ("post22_47", gt_p22, legal_p22, meta_cut, "ALL47"),
        "val39_cut2021": ("val39_cut2021", gt_v39, legal_v39_cut, meta_cut, "ALL39"),
        "val39_prior": ("val39_prior", gt_v39, legal_v39_prior, meta_prior, "ALL39"),
    }

    # 4. Score all 13 blind bundles from blind_bundles_manifest.json
    bm = json.loads((C1 / "blind_bundles_manifest.json").read_text())
    assert bm["n_bundles"] == 13 and bm["valid_slots"] == 2188
    assert bm["resources"]["cpu_fallbacks"] == 0 and bm["resources"]["dropped"] == 0 and bm["resources"]["legacy_calls"] == 0

    panels_out: dict[str, dict[str, Any]] = {"post22_47": {}, "val39_cut2021": {}, "val39_prior": {}}
    per_q_new: dict[str, dict[str, Any]] = {"post22_47": {}, "val39_cut2021": {}, "val39_prior": {}}
    all_legality_ok = True

    for entry in bm["bundles"]:
        p_raw = entry["panel"]
        pname, gt_map, leg_map, tmeta, top_key = panel_cfg[p_raw]
        bdir = Path(entry["bundle_dir"])
        arm = entry["arm"]
        assert C.sha256_file(bdir / "bundle_manifest.json") == entry["bundle_manifest_sha256"]
        res = score_panel_bundle(bdir, pname, gt_map, leg_map, tmeta, usalign_bin=us_bin)
        if res["legality_errors"]:
            all_legality_ok = False
        # Add All-N 50A censored RMSD
        cens = [r["r1_rmsd_3bead"] if (r["r1_valid_hit"] and r["r1_rmsd_3bead"] is not None) else 50.0 for r in res["per_query"]]
        res["strata"][top_key]["r1_rmsd_cens50_mean"] = round(float(np.mean(cens)), 4)
        res["arm"] = arm
        res["screen_fast"] = entry["screen_fast"]
        res["screen_wide"] = entry["screen_wide"]
        res["extra_s10"] = entry["extra_s10"]
        res["continuation"] = entry["continuation"]
        panels_out[pname][arm] = {k: v for k, v in res.items() if k != "per_query"}
        per_q_new[pname][arm] = res["per_query"]

    # 5. Load frozen historical P0 & P1 per-query benchmarks (strictly read-only!)
    p0_pq = json.loads((P0_AUDIT / "AGY_BENCHMARK_PER_QUERY_P0.json").read_text())
    p1_pq = json.loads((P1_AUDIT / "AGY_BENCHMARK_PER_QUERY_P1.json").read_text())

    ref_pq = {
        "post22_47": {
            "US": p0_pq["ext_usalign_fullpool"],
            "G0_hist": p0_pq["ours_search3d_gpu_fullpool"],
            "R0": p0_pq["ours_t5b_reranker_3d"],
            "SeqOnly": p1_pq["post22_47"]["ours_seqonly_fast_offline_rfam"],
            "V05": p0_pq["protenix_v05_direct"],
        },
        "val39_cut2021": {
            "US": p1_pq["val39_cut2021"]["ext_usalign_val39_cut2021"],
            "G0_hist": p1_pq["val39_cut2021"]["ours_search3d_gpu_val39_cut2021"],
            "R0": p1_pq["val39_cut2021"]["ours_t5b_reranker_3d_val39_cut2021"],
            "SeqOnly": p1_pq["val39_cut2021"]["ours_seqonly_val39_cut2021"],
            "V05": p1_pq["val39_cut2021"]["protenix_v05_direct_val39"],
        },
        "val39_prior": {
            "US": p1_pq["val39_prior"]["ext_usalign_val39_prior"],
            "G0_hist": p1_pq["val39_prior"]["ours_search3d_gpu_val39_prior"],
            "R0": p1_pq["val39_prior"]["ours_t3_reranker_3d_val39_prior"],
            "SeqOnly": p1_pq["val39_prior"]["ours_seqonly_val39_prior"],
            "V05": p1_pq["val39_prior"]["protenix_v05_direct_val39"],
        },
    }

    # Verify G0 exact score parity vs historical ours_search3d_gpu!
    g0_score_parity = {}
    for pname in ("post22_47", "val39_cut2021", "val39_prior"):
        ma = {r["tid"]: r for r in per_q_new[pname]["G0"]}
        mb = {r["tid"]: r for r in ref_pq[pname]["G0_hist"]}
        max_tm = max(abs(ma[t]["r1_tm_c1"] - mb[t]["r1_tm_c1"]) for t in ma)
        max_lddt = max(abs(ma[t]["r1_lddt_c1"] - mb[t]["r1_lddt_c1"]) for t in ma)
        max_rmsd = max(abs((ma[t]["r1_rmsd_3bead"] or 0.0) - (mb[t]["r1_rmsd_3bead"] or 0.0)) for t in ma)
        g0_score_parity[pname] = {"max_tm_diff": max_tm, "max_lddt_diff": max_lddt, "max_rmsd_diff": max_rmsd, "exact_ok": max(max_tm, max_lddt, max_rmsd) <= 1e-9}

    # 6. Pre-registered 20,000-resample PDB-clustered paired bootstrap contrasts
    contrasts: dict[str, dict[str, Any]] = {}
    primary_list: list[tuple[str, str, dict[str, Any]]] = []

    for pname in ("post22_47", "val39_cut2021", "val39_prior"):
        contrasts[pname] = {}
        comb = dict(ref_pq[pname])
        comb.update(per_q_new[pname])
        pairs = [
            ("G1", "US", True),
            ("G1", "G0", True),
            ("R2", "R0", True),
            ("R2", "US", False),
            ("R2", "V05", False),
            ("R1", "R0", False),
            ("R1", "R2", False),
            ("R1", "US", False),
            ("R1", "G1", False),
        ]
        if pname == "post22_47":
            pairs.append(("R3", "R0", False))

        for a, b, is_primary in pairs:
            c_key = f"{a}_vs_{b}"
            tm_b = paired_cluster_bootstrap_20k(comb[a], comb[b], "r1_tm_c1")
            ld_b = paired_cluster_bootstrap_20k(comb[a], comb[b], "r1_lddt_c1")
            rm_b = paired_cluster_bootstrap_20k(comb[a], comb[b], "r1_rmsd_3bead")
            rc_b = paired_cluster_bootstrap_20k(comb[a], comb[b], "r1_rmsd_3bead", censor_fail=50.0)
            s10_b = paired_cluster_bootstrap_20k(comb[a], comb[b], "r1_succ_le10A")
            # Pre-registered non-inferiority bounds: TM LCB >= -0.01, lDDT LCB >= -0.01, RMSD UCB <= +0.5
            ni_pass = (tm_b["lcb95_1s"] >= -0.01) and (ld_b["lcb95_1s"] >= -0.01) and (rm_b["ucb95_1s"] <= 0.5)
            sup_lddt = ld_b["lcb95_1s"] > 0.0
            sup_tm = tm_b["lcb95_1s"] > 0.0
            sup_rmsd = rm_b["ucb95_1s"] < 0.0
            rec = {
                "primary": is_primary,
                "tm_allN": tm_b,
                "lddt_allN": ld_b,
                "rmsd_common": rm_b,
                "rmsd_cens50": rc_b,
                "succ_le10A": s10_b,
                "non_inferior_all3": ni_pass,
                "superior_tm": sup_tm,
                "superior_lddt": sup_lddt,
                "superior_rmsd": sup_rmsd,
            }
            contrasts[pname][c_key] = rec
            if is_primary:
                primary_list.append((pname, c_key, rec))

    # Holm correction across the 9 pre-registered primary comparisons (3 panels x 3 primary contrasts)
    for mkey in ("tm_allN", "lddt_allN", "rmsd_common"):
        pvs = [r[mkey]["p_two_sided"] for _, _, r in primary_list]
        adjs = holm_adjust(pvs)
        for (_, _, r), ap in zip(primary_list, adjs):
            r[mkey]["p_holm_9primary"] = ap

    # 7. Extract exact timing summary & strict >30x unrounded gate
    tsum = json.loads((C1 / "timing_summary_p0_v2.json").read_text())
    us_ref_s = {"post22": 38.30, "val39_cut2021": 58.17, "val39_prior": 77.52}
    us_ref_label = {"post22": "full_pool_4w", "val39_cut2021": "nw128_4w", "val39_prior": "nw128_4w"}
    speed_gates = {}
    for p_raw in ("post22", "val39_cut2021", "val39_prior"):
        g1_4w = tsum["routes"][f"{p_raw}__G1__4w"] if "routes" in tsum else None
        # Parse dynamically depending on timing_summary_p0_v2.json schema
        speed_gates[p_raw] = {"us_ref_s": us_ref_s[p_raw], "us_ref_scope": us_ref_label[p_raw]}

    # Also compute exact timing medians directly from timings_p0_v2.jsonl so zero schema assumptions!
    t_rows = [json.loads(l) for l in (C1 / "wave1cb/timings_p0_v2.jsonl").read_text().splitlines() if l.strip()]
    timing_table: dict[str, dict[str, Any]] = {}
    grouped: dict[tuple[str, str, int, str], list[dict[str, Any]]] = {}
    for tr in t_rows:
        key = (tr["panel"], tr["arm"], int(tr["workers"]), tr["stage"])
        grouped.setdefault(key, []).append(tr)
    for (p_raw, arm, w, st), items in sorted(grouped.items()):
        if st == "warmup":
            continue
        kstr = f"{p_raw}__{arm}__{w}w__{st}"
        walls = [float(x["wall_s"]) for x in items]
        matchers = [float(x.get("matcher_s", x.get("gpu_matcher_s", x.get("geometry_s", 0.0)))) for x in items]
        rec_t = {
            "n": len(items),
            "wall_s_values": [round(v, 6) for v in walls],
            "wall_s_median": round(float(np.median(walls)), 6),
            "matcher_s_values": [round(v, 6) for v in matchers],
            "matcher_s_median": round(float(np.median(matchers)), 6),
        }
        if arm == "G1" and w == 4 and st == "warm":
            ref = us_ref_s[p_raw]
            w_med = float(np.median(walls))
            m_med = float(np.median(matchers))
            rec_t["speedup_vs_us_end_to_disk"] = round(ref / w_med, 3) if w_med > 0 else None
            rec_t["speedup_vs_us_matcher"] = round(ref / m_med, 3) if m_med > 0 else None
            rec_t["strict_gt30x_end_to_disk"] = bool(w_med < ref / 30.0)
            rec_t["strict_gt30x_matcher"] = bool(m_med < ref / 30.0) if m_med > 0 else None
            rec_t["us_ref_s"] = ref
            rec_t["us_ref_scope"] = us_ref_label[p_raw]
        timing_table[kstr] = rec_t

    overall_pass = bool(
        all_sha_ok
        and locks["ok"]
        and all_legality_ok
        and all(v["exact_ok"] for v in g0_score_parity.values())
    )

    report = {
        "audit_utc": datetime.now(timezone.utc).isoformat(),
        "overall_audit_pass": overall_pass,
        "total_sha256_checked": total_sha_checked,
        "sha256_audits": sha_audits,
        "locks": locks,
        "all_legality_ok": all_legality_ok,
        "g0_historical_score_parity": g0_score_parity,
        "resources": bm["resources"],
        "panels": panels_out,
        "paired_contrasts_20k": contrasts,
        "timings_summary": timing_table,
    }
    (AUDIT / "AGY_P0_SEARCH3D_V2_AUDIT.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    (AUDIT / "AGY_P0_SEARCH3D_V2_PER_QUERY.json").write_text(json.dumps(per_q_new, indent=2, ensure_ascii=False) + "\n")

    # Pretty console table!
    print(f"=== AGY P0 SEARCH3D V2 GLOBAL AUDIT: overall_audit_pass={overall_pass} | SHA256={total_sha_checked} OK={all_sha_ok} | LOCKS OK={locks['ok']} | LEGALITY OK={all_legality_ok} | G0_PARITY={all(v['exact_ok'] for v in g0_score_parity.values())} ===")
    for pname, top_key in (("post22_47", "ALL47"), ("val39_cut2021", "ALL39"), ("val39_prior", "ALL39")):
        print(f"\n--- PANEL: {pname} ({top_key}) ---")
        # Show baselines first, then new arms
        for rname in ("US", "G0_hist", "R0", "SeqOnly", "V05"):
            rows = ref_pq[pname][rname]
            n = len(rows)
            tm = np.mean([r["r1_tm_c1"] for r in rows])
            ld = np.mean([r["r1_lddt_c1"] for r in rows])
            rmsds = [r["r1_rmsd_3bead"] for r in rows if r["r1_valid_hit"] and r["r1_rmsd_3bead"] is not None]
            s10 = np.mean([1.0 if (r["r1_valid_hit"] and r["r1_rmsd_3bead"] is not None and r["r1_rmsd_3bead"] <= 10.0) else 0.0 for r in rows])
            b4 = np.mean([r["b4_rmsd_3bead"] for r in rows if r["b4_valid_hit"] and r["b4_rmsd_3bead"] is not None])
            print(f"  [REF] {rname:8s} | hits={len(rmsds):2d}/{n} | TM={tm:.4f} | lDDT={ld:.4f} | RMSD={np.mean(rmsds):6.2f} Å | <=10Å={100*s10:5.1f}% | B4_RMSD={b4:5.2f} Å")
        for arm in ("G0", "G1", "R2", "R1", "R3"):
            if arm not in panels_out[pname]:
                continue
            s = panels_out[pname][arm]["strata"][top_key]
            us_d = panels_out[pname][arm]["usalign_tm1_mean_abs_diff"]
            print(f"  [NEW] {arm:8s} | hits={s['r1_n_hits']:2d}/{s['n']} | TM={s['r1_tm_allN_mean']:.4f} | lDDT={s['r1_lddt_allN_mean']:.4f} | RMSD={s['r1_rmsd_cond_mean']:6.2f} Å | <=10Å={100*s['r1_succ_le10A']:5.1f}% | B4_RMSD={s['b4_rmsd_cond_mean']:5.2f} Å | US_diff={us_d}")
        print(f"  -- 20k PDB-Cluster Paired Contrasts ({pname}) --")
        for ck, cv in contrasts[pname].items():
            tm = cv["tm_allN"]; ld = cv["lddt_allN"]; rm = cv["rmsd_common"]
            tag = "PRIM" if cv["primary"] else "DIAG"
            print(f"    [{tag}] {ck:10s}: ΔTM={tm['delta']:+.4f} (LCB={tm['lcb95_1s']:+.4f}, p={tm['p_two_sided']:.4f}) | ΔlDDT={ld['delta']:+.4f} (LCB={ld['lcb95_1s']:+.4f}, p={ld['p_two_sided']:.4f}) | ΔRMSD={rm['delta']:+.2f}Å (UCB={rm['ucb95_1s']:+.2f}Å, p={rm['p_two_sided']:.4f}) | NI={cv['non_inferior_all3']}")
    print("\n--- 4w WARM TIMING HIGHLIGHTS ---")
    for k, v in sorted(timing_table.items()):
        if "__4w__warm" in k:
            extra = f" | vs_US: end={v.get('speedup_vs_us_end_to_disk')}x (gt30x={v.get('strict_gt30x_end_to_disk')}), match={v.get('speedup_vs_us_matcher')}x" if "speedup_vs_us_end_to_disk" in v else ""
            print(f"  {k:30s}: wall={v['wall_s_median']:.4f}s | matcher={v['matcher_s_median']:.4f}s{extra}")


if __name__ == "__main__":
    main()
