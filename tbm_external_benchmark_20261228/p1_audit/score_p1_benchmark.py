#!/usr/bin/env python3
"""AGY Independent Sealed-GT Scorer & Auditor for P1 (POST22_47 fast-Rfam/nhmmer/NW20-ablation + val39 cut2021 & prior)."""
from __future__ import annotations

import json
import pickle
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

if int(np.__version__.split(".")[0]) < 2:
    sys.modules["numpy._core.numeric"] = np.core.numeric
    sys.modules["numpy._core.multiarray"] = np.core.multiarray

BASE = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
U_SCRIPTS = BASE / "work_tbm_upperbound_20261225/scripts"
ROOT = BASE / "work_tbm_benchmark_20261228"
P0_AUDIT = ROOT / "audit"
P1_AUDIT = ROOT / "p1_audit"
P1_A = ROOT / "p1_trackA_ours_and_3d"
P1_B = ROOT / "p1_trackB_val39_external"

sys.path.insert(0, str(U_SCRIPTS))
sys.path.insert(0, str(P0_AUDIT))
import tbm_metrics as M  # noqa: E402
import shared_eval_contract as C  # noqa: E402
from score_post22_benchmark import (  # noqa: E402
    eval_c1_native_against_query,
    paired_cluster_bootstrap,
    usalign_tmscore1,
    verify_sha256_manifest,
)


def audit_p1_locks() -> dict[str, Any]:
    windows = []
    for track, p in [("p1_trackA", P1_A / "locks_p1_trackA.jsonl"), ("p1_trackB", P1_B / "locks_p1_trackB.jsonl")]:
        if not p.is_file():
            continue
        for idx, line in enumerate(p.read_text().splitlines()):
            if not line.strip():
                continue
            rec = json.loads(line)
            s_str = rec.get("start") or rec.get("begin")
            e_str = rec.get("end")
            s = datetime.fromisoformat(s_str)
            e = datetime.fromisoformat(e_str)
            assert e >= s, f"Invalid lock window {track}#{idx}: {s} > {e}"
            windows.append({
                "track": track,
                "stage": rec.get("stage", f"{track}#{idx}"),
                "start": s_str,
                "end": e_str,
                "start_ts": s.timestamp(),
                "end_ts": e.timestamp(),
                "duration_s": round(e.timestamp() - s.timestamp(), 3),
                "ok": rec.get("ok", True),
            })
    windows.sort(key=lambda w: (w["start_ts"], w["end_ts"]))
    overlaps = []
    for i in range(1, len(windows)):
        prev, cur = windows[i - 1], windows[i]
        gap = cur["start_ts"] - prev["end_ts"]
        if gap < 0:
            overlaps.append({
                "prev": f"{prev['track']}:{prev['stage']}",
                "cur": f"{cur['track']}:{cur['stage']}",
                "overlap_s": round(-gap, 6),
            })
    return {
        "n_p1_trackA": sum(1 for w in windows if w["track"] == "p1_trackA"),
        "n_p1_trackB": sum(1 for w in windows if w["track"] == "p1_trackB"),
        "total_windows": len(windows),
        "overlaps": overlaps,
        "ok": len(overlaps) == 0 and len(windows) > 0,
    }


def score_panel_bundle(
    bundle_dir: Path,
    panel_name: str,
    gt_by_tid: dict[str, dict[str, Any]],
    legal_by_tid: dict[str, dict[str, Any]],
    tpl_meta_by_row: dict[int, dict[str, Any]],
    usalign_bin: Path | None = None,
) -> dict[str, Any]:
    manifest = json.loads((bundle_dir / "bundle_manifest.json").read_text())
    view = manifest["view"]
    assert C.sha256_file(bundle_dir / "predictions.jsonl") == manifest["predictions_jsonl_sha256"]
    records = [json.loads(l) for l in (bundle_dir / "predictions.jsonl").read_text().splitlines() if l.strip()]
    expected_n = len(gt_by_tid)
    assert len(records) == expected_n, f"{bundle_dir}: expected {expected_n}, got {len(records)}"

    per_query = []
    legality_errors = []
    us_diffs = []

    for rec in records:
        tid = rec["tid"]
        gt = gt_by_tid[tid]
        legal = legal_by_tid[tid]
        legal_set = set(legal["legal_rows"])
        if view != "direct_3d" and rec.get("legal_rows_sha256") and rec["legal_rows_sha256"] != legal["legal_rows_sha256"]:
            legality_errors.append(f"{tid}: legal_rows_sha256 mismatch")

        npz_rel = f"coords/{tid}.npz"
        npz_path = bundle_dir / npz_rel
        npz_data = None
        if npz_path.is_file():
            if npz_rel in manifest["coord_files"]:
                assert C.sha256_file(npz_path) == manifest["coord_files"][npz_rel]
            npz_data = np.load(npz_path)

        slots = rec.get("slots", [])
        max_k = 5 if view == "native_c1" else 4
        slot_scores = []
        for s in slots[:max_k]:
            valid_hit = bool(s.get("valid_hit", False))
            tpl_row = s.get("tpl_row_id")
            if valid_hit and view != "direct_3d" and tpl_row is not None:
                if int(tpl_row) not in legal_set:
                    legality_errors.append(f"{tid} slot {s['slot_idx']}: illegal tpl_row_id={tpl_row}")
                if tpl_meta_by_row[int(tpl_row)]["pdb_id"] == gt["pdb_id"]:
                    legality_errors.append(f"{tid} slot {s['slot_idx']}: SAME PDB LEAKAGE {gt['pdb_id']}")
            if not valid_hit:
                slot_scores.append({
                    "slot_idx": s.get("slot_idx", len(slot_scores)),
                    "valid_hit": False,
                    "direct_c1_cov": float(s.get("direct_c1_cov", 0.0)),
                    "rmsd_3bead": None, "rmsd_c1": None, "tm_c1": 0.0, "lddt_c1": 0.0,
                })
                continue

            ckey = s["coord_key"]
            assert npz_data is not None and ckey in npz_data.files
            arr = npz_data[ckey]
            if s.get("pred_sha256"):
                assert C.sha256_bytes(np.ascontiguousarray(arr, dtype=np.float32).tobytes()) == s["pred_sha256"]
            assert np.all(np.isfinite(arr))
            if view in ("unified_3bead", "direct_3d"):
                assert arr.shape == (gt["length"], 3, 3)
                ev = M.evaluate_prediction_against_query(arr, gt)
                sc = {
                    "slot_idx": s.get("slot_idx", len(slot_scores)),
                    "valid_hit": True,
                    "direct_c1_cov": float(s.get("direct_c1_cov", 1.0 if view == "direct_3d" else 0.0)),
                    "chain_id": ev["chain_id"],
                    "rmsd_3bead": ev["rmsd_3bead"],
                    "rmsd_c1": ev["rmsd_c1"],
                    "tm_c1": ev["tm_c1"],
                    "lddt_c1": ev["lddt_c1"],
                }
            else:
                assert arr.shape == (gt["length"], 3)
                ev = eval_c1_native_against_query(arr, gt)
                sc = {
                    "slot_idx": s.get("slot_idx", len(slot_scores)),
                    "valid_hit": True,
                    "direct_c1_cov": float(s.get("direct_c1_cov", 0.0)),
                    "chain_id": ev["chain_id"],
                    "rmsd_3bead": None,
                    "rmsd_c1": ev["rmsd_c1"],
                    "tm_c1": ev["tm_c1"],
                    "lddt_c1": ev["lddt_c1"],
                }
            slot_scores.append(sc)

        r1 = slot_scores[0] if slot_scores else {
            "valid_hit": False, "direct_c1_cov": 0.0, "rmsd_3bead": None, "rmsd_c1": None, "tm_c1": 0.0, "lddt_c1": 0.0,
        }
        us_tm = None
        if usalign_bin is not None and r1["valid_hit"] and npz_data is not None:
            ckey = slots[0]["coord_key"]
            arr = npz_data[ckey]
            pred_c1 = arr[:, 2, :] if arr.ndim == 3 else arr
            chains = gt.get("all_chains") or [{"chain_id": gt["chain_id"], "coords_3bead": gt["coords_3bead"]}]
            gt_ch = next((c for c in chains if c["chain_id"] == r1.get("chain_id")), chains[0])
            us_tm = usalign_tmscore1(usalign_bin, gt["seq"], pred_c1, gt_ch["coords_3bead"][:, 2, :])
            if us_tm is not None:
                us_diffs.append(abs(us_tm - r1["tm_c1"]))

        valid_top4 = [s for s in slot_scores[:4] if s["valid_hit"]]
        if valid_top4:
            key_fn = (lambda x: x["rmsd_3bead"]) if view in ("unified_3bead", "direct_3d") else (lambda x: x["rmsd_c1"])
            b4 = min(valid_top4, key=key_fn)
        else:
            b4 = {"valid_hit": False, "rmsd_3bead": None, "rmsd_c1": None, "tm_c1": 0.0, "lddt_c1": 0.0}

        per_query.append({
            "tid": tid,
            "pdb_id": gt["pdb_id"],
            "length": gt["length"],
            "n_chains_manifest": int(gt.get("n_chains_manifest", 1)),
            "strictly_novel_vs_pre2021": bool(gt.get("strictly_novel_vs_pre2021", False)),
            "exact_seq_in_le2021": bool(gt.get("exact_seq_in_le2021", False)),
            "r1_valid_hit": r1["valid_hit"],
            "r1_direct_c1_cov": r1["direct_c1_cov"],
            "r1_rmsd_3bead": r1["rmsd_3bead"],
            "r1_rmsd_c1": r1["rmsd_c1"],
            "r1_tm_c1": r1["tm_c1"],
            "r1_usalign_tm1": round(us_tm, 4) if us_tm is not None else None,
            "r1_lddt_c1": r1["lddt_c1"],
            "b4_valid_hit": b4["valid_hit"],
            "b4_rmsd_3bead": b4["rmsd_3bead"],
            "b4_rmsd_c1": b4["rmsd_c1"],
            "b4_tm_c1": b4["tm_c1"],
            "b4_lddt_c1": b4["lddt_c1"],
        })

    def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        r1_hits = [r for r in rows if r["r1_valid_hit"]]
        b4_hits = [r for r in rows if r["b4_valid_hit"]]
        rk = "r1_rmsd_3bead" if view in ("unified_3bead", "direct_3d") else "r1_rmsd_c1"
        bk = "b4_rmsd_3bead" if view in ("unified_3bead", "direct_3d") else "b4_rmsd_c1"
        r1_rmsds = [r[rk] for r in r1_hits if r[rk] is not None]
        b4_rmsds = [r[bk] for r in b4_hits if r[bk] is not None]
        return {
            "n": n,
            "r1_n_hits": len(r1_hits),
            "r1_hit_rate": round(len(r1_hits) / n, 4),
            "r1_cov70_rate": round(sum(1 for r in rows if r["r1_valid_hit"] and r["r1_direct_c1_cov"] >= 0.70) / n, 4),
            "r1_tm_allN_mean": round(float(np.mean([r["r1_tm_c1"] for r in rows])), 4),
            "r1_tm_allN_median": round(float(np.median([r["r1_tm_c1"] for r in rows])), 4),
            "r1_lddt_allN_mean": round(float(np.mean([r["r1_lddt_c1"] for r in rows])), 4),
            "r1_direct_c1_cov_mean": round(float(np.mean([r["r1_direct_c1_cov"] for r in rows])), 4),
            "r1_rmsd_cond_mean": round(float(np.mean(r1_rmsds)), 4) if r1_rmsds else None,
            "r1_rmsd_cond_median": round(float(np.median(r1_rmsds)), 4) if r1_rmsds else None,
            "r1_succ_le5A": round(sum(1 for r in rows if r["r1_valid_hit"] and r[rk] is not None and r[rk] <= 5.0) / n, 4),
            "r1_succ_le10A": round(sum(1 for r in rows if r["r1_valid_hit"] and r[rk] is not None and r[rk] <= 10.0) / n, 4),
            "r1_succ_le15A": round(sum(1 for r in rows if r["r1_valid_hit"] and r[rk] is not None and r[rk] <= 15.0) / n, 4),
            "r1_succ_le20A": round(sum(1 for r in rows if r["r1_valid_hit"] and r[rk] is not None and r[rk] <= 20.0) / n, 4),
            "b4_n_hits": len(b4_hits),
            "b4_tm_allN_mean": round(float(np.mean([r["b4_tm_c1"] for r in rows])), 4),
            "b4_rmsd_cond_mean": round(float(np.mean(b4_rmsds)), 4) if b4_rmsds else None,
            "b4_rmsd_cond_median": round(float(np.median(b4_rmsds)), 4) if b4_rmsds else None,
        }

    if panel_name == "post22_47":
        strata = {
            "ALL47": per_query,
            "EXACT_NOVEL_SEQ_42": [r for r in per_query if not r["exact_seq_in_le2021"]],
            "SINGLE_CHAIN_29": [r for r in per_query if r["n_chains_manifest"] == 1],
            "SC_STRICTLY_NOVEL_17": [r for r in per_query if r["n_chains_manifest"] == 1 and r["strictly_novel_vs_pre2021"]],
            "MULTICHAIN_18": [r for r in per_query if r["n_chains_manifest"] > 1],
        }
    else:
        strata = {
            "ALL39": per_query,
            "SHORT_LE100": [r for r in per_query if r["length"] <= 100],
            "LONG_GT100": [r for r in per_query if r["length"] > 100],
        }

    return {
        "panel": panel_name,
        "bundle_key": bundle_dir.name,
        "method_id": manifest["method_id"],
        "tier": manifest["tier"],
        "view": view,
        "description": manifest["description"],
        "bundle_dir": str(bundle_dir),
        "predictions_jsonl_sha256": manifest["predictions_jsonl_sha256"],
        "legality_errors": legality_errors,
        "usalign_tm1_max_abs_diff": round(float(max(us_diffs)), 4) if us_diffs else None,
        "usalign_tm1_mean_abs_diff": round(float(np.mean(us_diffs)), 4) if us_diffs else None,
        "strata": {k: summarize(v) for k, v in strata.items()},
        "per_query": per_query,
    }


def main() -> None:
    gt_p22 = {r["tid"]: r for r in pickle.loads((P0_AUDIT / "post22_47_gt_sealed.pkl").read_bytes())}
    gt_v39 = {r["tid"]: r for r in pickle.loads((P1_AUDIT / "val39_gt_sealed.pkl").read_bytes())}
    legal_p22 = json.loads((P0_AUDIT / "frozen_inputs/legal_rows_by_query.json").read_text())["queries"]
    legal_v39_cut = json.loads((P1_AUDIT / "frozen_inputs/legal_rows_val39_cut2021.json").read_text())["queries"]
    legal_v39_prior = json.loads((P1_AUDIT / "frozen_inputs/legal_rows_val39_prior.json").read_text())["queries"]
    meta_cut = {m["row_id"]: m for m in json.loads((P0_AUDIT / "frozen_inputs/templates_le2021_4966_meta.json").read_text())}
    meta_prior = {m["row_id"]: m for m in json.loads((P1_AUDIT / "frozen_inputs/templates_prior_7925_meta.json").read_text())}

    us_bin = ROOT / "trackB_external_tbm/third_party/USalign/USalign"
    us_bin = us_bin if us_bin.is_file() else None

    sha_audits = {
        "p1_frozen": verify_sha256_manifest(P1_AUDIT / "P1_FROZEN_INPUTS.sha256"),
        "p1_trackA": verify_sha256_manifest(P1_A / "SHA256SUMS"),
        "p1_trackB": verify_sha256_manifest(P1_B / "SHA256SUMS"),
    }
    locks = audit_p1_locks()

    panel_specs = [
        ("post22_47", [P1_A / "bundles_post22", P1_B / "bundles_post22"], gt_p22, legal_p22, meta_cut),
        ("val39_cut2021", [P1_A / "bundles_val39_cut2021", P1_A / "bundles_val39", P1_B / "bundles_val39_cut2021"], gt_v39, legal_v39_cut, meta_cut),
        ("val39_prior", [P1_A / "bundles_val39_prior", P1_A / "bundles_val39", P1_B / "bundles_val39_prior"], gt_v39, legal_v39_prior, meta_prior),
    ]

    panels_out: dict[str, dict[str, Any]] = {}
    per_q_out: dict[str, dict[str, Any]] = {}
    all_legality_ok = True

    for pname, dirs, gt_map, leg_map, tmeta in panel_specs:
        panels_out[pname] = {}
        per_q_out[pname] = {}
        for d in dirs:
            if not d.is_dir():
                continue
            for mp in sorted(d.glob("*/bundle_manifest.json")):
                res = score_panel_bundle(mp.parent, pname, gt_map, leg_map, tmeta, usalign_bin=us_bin)
                bkey = res["bundle_key"]
                if res["legality_errors"]:
                    all_legality_ok = False
                panels_out[pname][bkey] = {k: v for k, v in res.items() if k != "per_query"}
                per_q_out[pname][bkey] = res["per_query"]

    # Compute key paired contrasts per panel
    contrasts: dict[str, dict[str, Any]] = {}
    # Load P0 per-query for POST22 comparisons
    p0_pq = json.loads((P0_AUDIT / "AGY_BENCHMARK_PER_QUERY_P0.json").read_text())
    p22_all = dict(p0_pq)
    p22_all.update(per_q_out["post22_47"])

    contrasts["post22_47"] = {}
    for a, b in [
        ("ours_seqonly_fast_offline_rfam", "ours_seqonly_fresh_online"),
        ("ours_seqonly_fast_offline_rfam", "ext_rnapro_sol1"),
        ("ours_seqonly_fast_offline_rfam", "ext_kaggle_sol2"),
        ("ours_seqonly_fast_offline_rfam", "ext_nhmmer_nw"),
        ("ablation_nw20_pairc2f_nworder", "ext_nw_fullpool"),
        ("ablation_nw20_pairc2f_rerank", "ablation_nw20_pairc2f_nworder"),
        ("ablation_nw20_usalign_nworder", "ext_nw_fullpool"),
        ("ablation_nw20_usalign_rerank", "ablation_nw20_pairc2f_rerank"),
    ]:
        if a in p22_all and b in p22_all:
            contrasts["post22_47"][f"{a}__vs__{b}"] = {
                "tm_allN": paired_cluster_bootstrap(p22_all[a], p22_all[b], "r1_tm_c1"),
                "lddt_allN": paired_cluster_bootstrap(p22_all[a], p22_all[b], "r1_lddt_c1"),
                "rmsd_common": paired_cluster_bootstrap(p22_all[a], p22_all[b], "r1_rmsd_3bead"),
            }

    for pname, our_seq, our_3d, our_s3d, us_key in [
        ("val39_cut2021", "ours_seqonly_val39_cut2021", "ours_t5b_reranker_3d_val39_cut2021", "ours_search3d_gpu_val39_cut2021", "ext_usalign_val39_cut2021"),
        ("val39_prior", "ours_seqonly_val39_prior", "ours_t3_reranker_3d_val39_prior", "ours_search3d_gpu_val39_prior", "ext_usalign_val39_prior"),
    ]:
        pq = per_q_out[pname]
        contrasts[pname] = {}
        for a, b in [
            (our_seq, "ext_rnapro_sol1"),
            (our_seq, "ext_kaggle_sol2"),
            (our_seq, "ext_nw_fullpool"),
            (our_seq, "ext_blastn_nw"),
            (our_seq, "ext_rfam_cm_nw_fallback"),
            (our_3d, our_seq),
            (our_3d, "ext_rnapro_sol1"),
            (our_3d, "ext_kaggle_sol2"),
            (our_3d, us_key),
            (our_3d, "protenix_v05_direct_val39"),
            (our_s3d, us_key),
        ]:
            if a in pq and b in pq:
                contrasts[pname][f"{a}__vs__{b}"] = {
                    "tm_allN": paired_cluster_bootstrap(pq[a], pq[b], "r1_tm_c1"),
                    "lddt_allN": paired_cluster_bootstrap(pq[a], pq[b], "r1_lddt_c1"),
                    "rmsd_common": paired_cluster_bootstrap(pq[a], pq[b], "r1_rmsd_3bead"),
                }

    report = {
        "audit_utc": datetime.now(timezone.utc).isoformat(),
        "sha256_audits": sha_audits,
        "timing_locks": locks,
        "all_legality_ok": all_legality_ok,
        "panels": panels_out,
        "paired_contrasts": contrasts,
        "overall_pass": bool(all(v["ok"] for v in sha_audits.values()) and locks["ok"] and all_legality_ok),
    }
    (P1_AUDIT / "AGY_BENCHMARK_AUDIT_P1.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    (P1_AUDIT / "AGY_BENCHMARK_PER_QUERY_P1.json").write_text(json.dumps(per_q_out, indent=2, ensure_ascii=False) + "\n")

    summary = {"overall_pass": report["overall_pass"], "locks": locks, "sha256_audits": sha_audits, "all_legality_ok": all_legality_ok, "panels": {}}
    for pname, mdict in panels_out.items():
        top_key = "ALL47" if pname == "post22_47" else "ALL39"
        summary["panels"][pname] = {
            k: {
                "tier": v["tier"], "view": v["view"],
                "hit": v["strata"][top_key]["r1_n_hits"],
                "tm": v["strata"][top_key]["r1_tm_allN_mean"],
                "lddt": v["strata"][top_key]["r1_lddt_allN_mean"],
                "rmsd": v["strata"][top_key]["r1_rmsd_cond_mean"],
                "b4_rmsd": v["strata"][top_key]["b4_rmsd_cond_mean"],
            }
            for k, v in mdict.items()
        }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    sys.exit(0 if report["overall_pass"] else 1)


if __name__ == "__main__":
    main()
