#!/usr/bin/env python3
"""AGY Independent Sealed-GT Scorer, Lock/SHA256 Auditor, Paired Bootstrap & Pareto Plotter for P0 POST22_47 Benchmark.

ONLY AGY runs this script AFTER Track A (Codex #1) and Track B (Codex #2) seal their blind prediction bundles.
"""
from __future__ import annotations

import hashlib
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
AUDIT = ROOT / "audit"
TRACKA = ROOT / "trackA_ours_and_3d"
TRACKB = ROOT / "trackB_external_tbm"

sys.path.insert(0, str(U_SCRIPTS))
sys.path.insert(0, str(AUDIT))
import tbm_metrics as M  # noqa: E402
import shared_eval_contract as C  # noqa: E402


def verify_sha256_manifest(manifest_path: Path) -> dict[str, Any]:
    if not manifest_path.is_file():
        return {"manifest": str(manifest_path), "n_entries": 0, "ok": False, "stderr": "missing"}
    res = subprocess.run(
        ["sha256sum", "-c", "--quiet", str(manifest_path)],
        cwd=manifest_path.parent,
        capture_output=True,
        text=True,
    )
    lines = [l for l in manifest_path.read_text().splitlines() if l.strip()]
    return {
        "manifest": str(manifest_path),
        "n_entries": len(lines),
        "ok": res.returncode == 0,
        "stderr": res.stderr.strip()[:500],
    }


def audit_locks() -> dict[str, Any]:
    windows = []
    for track, p in [("trackA", TRACKA / "locks_trackA.jsonl"), ("trackB", TRACKB / "locks_trackB.jsonl")]:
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
        "n_trackA": sum(1 for w in windows if w["track"] == "trackA"),
        "n_trackB": sum(1 for w in windows if w["track"] == "trackB"),
        "total_windows": len(windows),
        "overlaps": overlaps,
        "ok": len(overlaps) == 0 and len(windows) > 0,
    }


def eval_c1_native_against_query(pred_c1: np.ndarray, gt_entry: dict[str, Any]) -> dict[str, Any]:
    """Evaluate single-point C1' (L, 3) against all homomer chains using C1' RMSD chain selection."""
    chains = gt_entry.get("all_chains") or [{"chain_id": gt_entry["chain_id"], "coords_3bead": gt_entry["coords_3bead"]}]
    best = None
    for ch in chains:
        gt_c1 = np.asarray(ch["coords_3bead"][:, 2, :], dtype=np.float32)
        ok = np.all(np.isfinite(pred_c1), axis=1) & np.all(np.isfinite(gt_c1), axis=1)
        n_gt = int(np.sum(np.all(np.isfinite(gt_c1), axis=1)))
        if ok.sum() < 3:
            continue
        rmsd_c1 = M.kabsch_rmsd(pred_c1[ok], gt_c1[ok])
        tm_c1 = M.tm_score_fixed_correspondence(pred_c1[ok], gt_c1[ok], L_norm=max(n_gt, 1))
        lddt = M.lddt_c1(pred_c1, gt_c1)
        res = {
            "chain_id": ch["chain_id"],
            "rmsd_3bead": None,
            "rmsd_c1": round(float(rmsd_c1), 4),
            "tm_c1": round(float(tm_c1), 4),
            "lddt_c1": round(float(lddt), 4),
            "n_c1_eval": int(ok.sum()),
        }
        if best is None or res["rmsd_c1"] < best["rmsd_c1"]:
            best = res
    return best or {
        "chain_id": "",
        "rmsd_3bead": None,
        "rmsd_c1": float("nan"),
        "tm_c1": 0.0,
        "lddt_c1": 0.0,
        "n_c1_eval": 0,
    }


def write_c1_pdb(path: Path, seq: str, coords_c1: np.ndarray) -> int:
    """Write minimal valid RNA PDB with exact residue numbering 1..L and atom name ' C1''."""
    lines = []
    atom_id = 1
    n_written = 0
    for i, (ch, xyz) in enumerate(zip(seq, coords_c1), start=1):
        if not np.all(np.isfinite(xyz)):
            continue
        res = ch if ch in ("A", "C", "G", "U") else "N"
        lines.append(
            f"ATOM  {atom_id:5d}  C1' {res:>3s} A{i:4d}    "
            f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00           C\n"
        )
        atom_id += 1
        n_written += 1
    lines.append("END\n")
    path.write_text("".join(lines))
    return n_written


def usalign_tmscore1(usalign_bin: Path, seq: str, pred_c1: np.ndarray, gt_c1: np.ndarray) -> float | None:
    """Independent US-align fixed-correspondence TM-score (-TMscore 1 -mol RNA -atom \" C1'\"), normalized by GT (chain 2)."""
    with tempfile.TemporaryDirectory(prefix="agy_us_") as td:
        p1 = Path(td) / "pred.pdb"
        p2 = Path(td) / "gt.pdb"
        if write_c1_pdb(p1, seq, pred_c1) < 3 or write_c1_pdb(p2, seq, gt_c1) < 3:
            return 0.0
        res = subprocess.run(
            [str(usalign_bin), str(p1), str(p2), "-mol", "RNA", "-atom", " C1'", "-TMscore", "1"],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            return None
        # Parse TM-score normalized by length of Structure_2 (GT)
        m = re.search(r"TM-score=\s*([0-9.]+)\s*\(normalized by length of Structure_2", res.stdout)
        return float(m.group(1)) if m else None


def score_bundle(
    bundle_dir: Path,
    gt_by_tid: dict[str, dict[str, Any]],
    legal_by_tid: dict[str, dict[str, Any]],
    tpl_meta_by_row: dict[int, dict[str, Any]],
    usalign_bin: Path | None = None,
) -> dict[str, Any]:
    """Independently verify bundle integrity, legality, and score every query against sealed GT."""
    manifest = json.loads((bundle_dir / "bundle_manifest.json").read_text())
    method_id = manifest["method_id"]
    view = manifest["view"]
    assert C.sha256_file(bundle_dir / "predictions.jsonl") == manifest["predictions_jsonl_sha256"], (
        f"predictions.jsonl SHA mismatch in {bundle_dir}"
    )

    records = [json.loads(l) for l in (bundle_dir / "predictions.jsonl").read_text().splitlines() if l.strip()]
    assert len(records) == 47, f"{method_id}: expected 47 queries, got {len(records)}"

    per_query = []
    legality_errors = []
    us_diffs = []

    for rec in records:
        tid = rec["tid"]
        gt = gt_by_tid[tid]
        legal = legal_by_tid[tid]
        legal_set = set(legal["legal_rows"])
        if rec.get("legal_rows_sha256") and rec["legal_rows_sha256"] != legal["legal_rows_sha256"]:
            legality_errors.append(f"{tid}: legal_rows_sha256 mismatch")

        npz_rel = f"coords/{tid}.npz"
        npz_path = bundle_dir / npz_rel
        npz_data = None
        if npz_path.is_file():
            if npz_rel in manifest["coord_files"]:
                assert C.sha256_file(npz_path) == manifest["coord_files"][npz_rel], f"coord SHA mismatch {npz_path}"
            npz_data = np.load(npz_path)

        slots = rec.get("slots", [])
        # Score up to top 4 slots for primary unified_3bead / direct_3d, or top 5 for native_c1
        max_k = 5 if view == "native_c1" else 4
        slot_scores = []
        for s in slots[:max_k]:
            valid_hit = bool(s.get("valid_hit", False))
            is_synth = bool(s.get("is_synthetic_fill", False))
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
                    "is_fallback": bool(s.get("is_fallback", False)),
                    "is_synthetic_fill": is_synth,
                    "fail_reason": s.get("fail_reason"),
                    "direct_c1_cov": float(s.get("direct_c1_cov", 0.0)),
                    "rmsd_3bead": None,
                    "rmsd_c1": None,
                    "tm_c1": 0.0,
                    "lddt_c1": 0.0,
                })
                continue

            ckey = s["coord_key"]
            assert npz_data is not None and ckey in npz_data.files, f"{method_id} {tid}: missing {ckey}"
            arr = npz_data[ckey]
            if s.get("pred_sha256"):
                assert C.sha256_bytes(np.ascontiguousarray(arr, dtype=np.float32).tobytes()) == s["pred_sha256"], (
                    f"{method_id} {tid} {ckey}: pred_sha256 mismatch"
                )
            assert np.all(np.isfinite(arr)), f"{method_id} {tid} {ckey}: non-finite coords"

            if view in ("unified_3bead", "direct_3d"):
                assert arr.shape == (gt["length"], 3, 3)
                ev = M.evaluate_prediction_against_query(arr, gt)
                sc = {
                    "slot_idx": s.get("slot_idx", len(slot_scores)),
                    "valid_hit": True,
                    "is_fallback": bool(s.get("is_fallback", False)),
                    "is_synthetic_fill": is_synth,
                    "fail_reason": None,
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
                    "is_fallback": bool(s.get("is_fallback", False)),
                    "is_synthetic_fill": is_synth,
                    "fail_reason": None,
                    "direct_c1_cov": float(s.get("direct_c1_cov", 0.0)),
                    "chain_id": ev["chain_id"],
                    "rmsd_3bead": None,
                    "rmsd_c1": ev["rmsd_c1"],
                    "tm_c1": ev["tm_c1"],
                    "lddt_c1": ev["lddt_c1"],
                }
            slot_scores.append(sc)

        # Rank-1 is STRICTLY slot 0 (NEVER promote slot 1!)
        r1 = slot_scores[0] if slot_scores else {
            "valid_hit": False, "is_fallback": False, "is_synthetic_fill": False,
            "direct_c1_cov": 0.0, "rmsd_3bead": None, "rmsd_c1": None, "tm_c1": 0.0, "lddt_c1": 0.0,
        }

        # Optional US-align -TMscore 1 independent audit on Rank-1 valid hit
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

        # Best@4 strictly from valid slots in slots[:4] (by minimum rmsd_3bead for 3bead, or rmsd_c1 for native_c1)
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
            "n_chains_manifest": gt["n_chains_manifest"],
            "strictly_novel_vs_pre2021": gt["strictly_novel_vs_pre2021"],
            "exact_seq_in_le2021": gt["exact_seq_in_le2021"],
            "r1_valid_hit": r1["valid_hit"],
            "r1_is_fallback": r1.get("is_fallback", False),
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
            "n_valid_slots_top4": len(valid_top4),
        })

    def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        r1_hits = [r for r in rows if r["r1_valid_hit"]]
        b4_hits = [r for r in rows if r["b4_valid_hit"]]
        rmsd_key = "r1_rmsd_3bead" if view in ("unified_3bead", "direct_3d") else "r1_rmsd_c1"
        b4_rmsd_key = "b4_rmsd_3bead" if view in ("unified_3bead", "direct_3d") else "b4_rmsd_c1"
        r1_rmsds = [r[rmsd_key] for r in r1_hits if r[rmsd_key] is not None]
        b4_rmsds = [r[b4_rmsd_key] for r in b4_hits if r[b4_rmsd_key] is not None]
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
            "r1_succ_le5A": round(sum(1 for r in rows if r["r1_valid_hit"] and r[rmsd_key] is not None and r[rmsd_key] <= 5.0) / n, 4),
            "r1_succ_le10A": round(sum(1 for r in rows if r["r1_valid_hit"] and r[rmsd_key] is not None and r[rmsd_key] <= 10.0) / n, 4),
            "r1_succ_le15A": round(sum(1 for r in rows if r["r1_valid_hit"] and r[rmsd_key] is not None and r[rmsd_key] <= 15.0) / n, 4),
            "r1_succ_le20A": round(sum(1 for r in rows if r["r1_valid_hit"] and r[rmsd_key] is not None and r[rmsd_key] <= 20.0) / n, 4),
            "b4_n_hits": len(b4_hits),
            "b4_tm_allN_mean": round(float(np.mean([r["b4_tm_c1"] for r in rows])), 4),
            "b4_rmsd_cond_mean": round(float(np.mean(b4_rmsds)), 4) if b4_rmsds else None,
            "b4_rmsd_cond_median": round(float(np.median(b4_rmsds)), 4) if b4_rmsds else None,
        }

    strata = {
        "ALL47": per_query,
        "EXACT_NOVEL_SEQ_42": [r for r in per_query if not r["exact_seq_in_le2021"]],
        "SINGLE_CHAIN_29": [r for r in per_query if r["n_chains_manifest"] == 1],
        "SC_STRICTLY_NOVEL_17": [r for r in per_query if r["n_chains_manifest"] == 1 and r["strictly_novel_vs_pre2021"]],
        "MULTICHAIN_18": [r for r in per_query if r["n_chains_manifest"] > 1],
    }

    return {
        "method_id": method_id,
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


def paired_cluster_bootstrap(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    metric: str = "r1_tm_c1",
    n_boot: int = 10000,
    seed: int = 20261228,
) -> dict[str, Any]:
    """Paired PDB-cluster bootstrap of (A - B) with 10,000 resamples."""
    assert len(rows_a) == len(rows_b)
    by_pdb: dict[str, list[float]] = {}
    diffs = []
    wins = losses = ties = 0
    for a, b in zip(rows_a, rows_b):
        assert a["tid"] == b["tid"]
        va, vb = a[metric], b[metric]
        if va is None or vb is None:
            continue
        d = float(va) - float(vb)
        diffs.append(d)
        by_pdb.setdefault(a["pdb_id"], []).append(d)
        if d > 1e-9:
            wins += 1
        elif d < -1e-9:
            losses += 1
        else:
            ties += 1
    if not diffs:
        return {"n_paired": 0}
    pdbs = sorted(by_pdb.keys())
    cluster_vals = [np.array(by_pdb[p], dtype=np.float64) for p in pdbs]
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    idx_mat = rng.integers(0, len(pdbs), size=(n_boot, len(pdbs)))
    for i in range(n_boot):
        s = 0.0
        cnt = 0
        for ci in idx_mat[i]:
            arr = cluster_vals[ci]
            s += float(arr.sum())
            cnt += len(arr)
        boot_means[i] = s / cnt
    obs = float(np.mean(diffs))
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    # Two-sided bootstrap p-value
    p_two = 2.0 * min(float(np.mean(boot_means <= 0.0)), float(np.mean(boot_means >= 0.0)))
    return {
        "n_paired": len(diffs),
        "n_pdb_clusters": len(pdbs),
        "mean_diff_A_minus_B": round(obs, 4),
        "ci95": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
        "p_two_sided": round(min(1.0, p_two), 5),
        "wins_A": wins,
        "losses_A": losses,
        "ties": ties,
    }


def main() -> None:
    gt_list = pickle.loads((AUDIT / "post22_47_gt_sealed.pkl").read_bytes())
    gt_by_tid = {r["tid"]: r for r in gt_list}
    legal = json.loads((AUDIT / "frozen_inputs/legal_rows_by_query.json").read_text())["queries"]
    tpl_meta = {m["row_id"]: m for m in json.loads((AUDIT / "frozen_inputs/templates_le2021_4966_meta.json").read_text())}

    sha_audits = {
        "p0_frozen": verify_sha256_manifest(AUDIT / "P0_FROZEN_INPUTS.sha256"),
        "trackA": verify_sha256_manifest(TRACKA / "SHA256SUMS"),
        "trackB": verify_sha256_manifest(TRACKB / "SHA256SUMS"),
    }
    locks = audit_locks()

    # Check if US-align binary passed P0a
    usalign_bin = None
    us_meta_path = TRACKB / "usalign_meta.json"
    if us_meta_path.is_file():
        um = json.loads(us_meta_path.read_text())
        if (um.get("fixture_pass") or um.get("passed") or um.get("fixtures_passed")) and um.get("binary_path") and Path(um["binary_path"]).is_file():
            usalign_bin = Path(um["binary_path"])

    # Discover all bundles in Track A and Track B (keyed by unique bundle dir name so native_c1 views are never overwritten!)
    bundles = sorted(list((TRACKA / "bundles").glob("*/bundle_manifest.json")) + list((TRACKB / "bundles").glob("*/bundle_manifest.json")))
    scored: dict[str, dict[str, Any]] = {}
    for mp in bundles:
        bkey = mp.parent.name
        res = score_bundle(mp.parent, gt_by_tid, legal, tpl_meta, usalign_bin=usalign_bin)
        res["bundle_key"] = bkey
        scored[bkey] = res

    # Pre-registered paired contrasts (All-N TM primary + common-success RMSD secondary)
    contrasts = {}
    pairs_to_test = [
        ("ours_seqonly_fresh_online", "ext_rnapro_sol1"),
        ("ours_seqonly_fresh_online", "ext_kaggle_sol2"),
        ("ours_seqonly_fresh_online", "ext_nw_fullpool"),
        ("ours_seqonly_fresh_online", "ext_blastn_nw"),
        ("ours_seqonly_fresh_online", "ext_rfam_cm_nw_fallback"),
        ("ours_t5b_reranker_3d", "ours_seqonly_fresh_online"),
        ("ours_t5b_reranker_3d", "protenix_v05_direct"),
        ("ours_t5b_reranker_3d", "ext_usalign_screen6016"),
        ("ours_dualgeom_only_3d", "ext_usalign_screen6016"),
        ("ours_search3d_gpu_fullpool", "ext_usalign_fullpool"),
    ]
    for a_id, b_id in pairs_to_test:
        if a_id in scored and b_id in scored:
            contrasts[f"{a_id}__vs__{b_id}"] = {
                "tm_allN": paired_cluster_bootstrap(scored[a_id]["per_query"], scored[b_id]["per_query"], "r1_tm_c1"),
                "lddt_allN": paired_cluster_bootstrap(scored[a_id]["per_query"], scored[b_id]["per_query"], "r1_lddt_c1"),
                "rmsd_common_hits": paired_cluster_bootstrap(scored[a_id]["per_query"], scored[b_id]["per_query"], "r1_rmsd_3bead"),
            }

    # Holm correction on the two primary pre-registered contrasts (SeqOnly vs sol1, sol2)
    prim_keys = ["ours_seqonly_fresh_online__vs__ext_rnapro_sol1", "ours_seqonly_fresh_online__vs__ext_kaggle_sol2"]
    prim_present = [k for k in prim_keys if k in contrasts]
    if prim_present:
        pvals = sorted([(contrasts[k]["tm_allN"]["p_two_sided"], k) for k in prim_present])
        m = len(pvals)
        for rank, (pv, k) in enumerate(pvals):
            contrasts[k]["tm_allN"]["p_holm_primary"] = round(min(1.0, pv * (m - rank)), 5)

    all_legality_ok = all(len(v["legality_errors"]) == 0 for v in scored.values())
    report = {
        "audit_utc": datetime.now(timezone.utc).isoformat(),
        "sha256_audits": sha_audits,
        "timing_locks": locks,
        "usalign_audit_bin": str(usalign_bin) if usalign_bin else None,
        "n_methods_scored": len(scored),
        "all_legality_ok": all_legality_ok,
        "methods": {k: {fk: fv for fk, fv in v.items() if fk != "per_query"} for k, v in scored.items()},
        "paired_contrasts": contrasts,
        "overall_pass": bool(all(v["ok"] for v in sha_audits.values()) and locks["ok"] and all_legality_ok and len(scored) > 0),
    }

    (AUDIT / "AGY_BENCHMARK_AUDIT_P0.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    (AUDIT / "AGY_BENCHMARK_PER_QUERY_P0.json").write_text(
        json.dumps({k: v["per_query"] for k, v in scored.items()}, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps({
        "overall_pass": report["overall_pass"],
        "n_methods_scored": report["n_methods_scored"],
        "locks": locks,
        "sha256_audits": sha_audits,
        "all_legality_ok": all_legality_ok,
        "headline_ALL47": {
            k: {
                "tier": v["tier"],
                "view": v["view"],
                "hit": v["strata"]["ALL47"]["r1_n_hits"],
                "tm_allN": v["strata"]["ALL47"]["r1_tm_allN_mean"],
                "lddt_allN": v["strata"]["ALL47"]["r1_lddt_allN_mean"],
                "rmsd_cond": v["strata"]["ALL47"]["r1_rmsd_cond_mean"],
                "b4_rmsd_cond": v["strata"]["ALL47"]["b4_rmsd_cond_mean"],
            }
            for k, v in scored.items()
        },
    }, indent=2, ensure_ascii=False))
    sys.exit(0 if report["overall_pass"] else 1)


if __name__ == "__main__":
    main()
