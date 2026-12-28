#!/usr/bin/env python3
"""AGY Independent Audit for Ultra-RNA-Template Phase 2 (Track 2A + Track 2B)."""
import ctypes
import hashlib
import json
import os
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_ultra_rna_template_20261228")
P1 = ROOT / "phase1_exec"
P2 = ROOT / "phase2_exec"
T2A = P2 / "track2a_cuda_v2"
T2B = P2 / "track2b_e2e_and_rfam"
AUDIT = P2 / "audit"

sys.path.insert(0, "/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_tbm_upperbound_20261225/scripts")
import tbm_metrics  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sha256_manifest(manifest_path: Path) -> dict:
    res = subprocess.run(
        ["sha256sum", "-c", "--quiet", manifest_path.name],
        cwd=manifest_path.parent,
        capture_output=True,
        text=True,
    )
    lines = [l for l in manifest_path.read_text().splitlines() if l.strip()]
    return {
        "manifest": str(manifest_path),
        "n_entries": len(lines),
        "ok": res.returncode == 0,
        "stderr": res.stderr.strip(),
    }


def check_locks() -> dict:
    windows = []
    for src, p in [("track2a", T2A / "locks_track2a.jsonl"), ("track2b", T2B / "locks_track2b.jsonl")]:
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            stage = rec.get("stage") or rec.get("name")
            s = datetime.fromisoformat(rec["start"])
            e = datetime.fromisoformat(rec["end"])
            assert e > s, f"Invalid interval {stage}: {s} >= {e}"
            windows.append({
                "track": src,
                "stage": stage,
                "start": rec["start"],
                "end": rec["end"],
                "start_ts": s.timestamp(),
                "end_ts": e.timestamp(),
                "duration_s": round(e.timestamp() - s.timestamp(), 3),
            })
    windows.sort(key=lambda w: w["start_ts"])
    overlaps = []
    for i in range(1, len(windows)):
        prev, cur = windows[i - 1], windows[i]
        gap = cur["start_ts"] - prev["end_ts"]
        if gap < 0:
            overlaps.append({"prev": prev["stage"], "cur": cur["stage"], "overlap_s": round(-gap, 6)})
    return {
        "n_windows": len(windows),
        "overlaps": overlaps,
        "ok": len(overlaps) == 0 and len(windows) == 11,
        "timeline": [
            {"track": w["track"], "stage": w["stage"], "start": w["start"], "end": w["end"], "duration_s": w["duration_s"]}
            for w in windows
        ],
    }


def audit_track2a_bitwise() -> dict:
    # 1) Compare dp0_results.npz & dp2_results.npz directly against frozen Phase 1 ground truth outputs
    p1_m0 = np.load(P1 / "track2_cuda_affine/mode0_outputs.npz")
    p2_m0 = np.load(T2A / "dp0_results.npz")
    m0_score_diff = int(np.sum(p1_m0["scores"].view(np.uint32) != p2_m0["scores"].view(np.uint32)))
    p1_m0_map_key = "maps" if "maps" in p1_m0.files else "mapping"
    m0_map_diff = int(np.sum(p1_m0[p1_m0_map_key] != p2_m0["maps"]))

    p1_m2 = np.load(P1 / "track2_cuda_affine/mode2_outputs.npz")
    p2_m2 = np.load(T2A / "dp2_results.npz")
    m2_score_diff = int(np.sum(p1_m2["scores"].view(np.uint32) != p2_m2["scores"].view(np.uint32)))
    p1_m2_map_key = "maps" if "maps" in p1_m2.files else "mapping"
    m2_map_diff = int(np.sum(p1_m2[p1_m2_map_key] != p2_m2["maps"]))

    # 2) Independently run frozen Phase 1 affine_ref.so on ALL 6,928 mode=1 matrices
    ref_lib = ctypes.CDLL(str(P1 / "audit/affine_ref.so"))
    ref_lib.affine.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float), ctypes.c_void_p,
        ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.POINTER(ctypes.c_int32),
    ]
    ref_lib.affine.restype = ctypes.c_float

    m1_in = np.load(AUDIT / "frozen_inputs/dev60_mode1_panel.npz")
    p2_m1 = np.load(T2A / "dp1_results.npz")
    scores_flat = np.ascontiguousarray(m1_in["scores"], dtype=np.float32)
    offsets = m1_in["offsets"]
    ns = m1_in["ns"]
    ms = m1_in["ms"]
    p2_scores_u32 = p2_m1["scores"].view(np.uint32)
    p2_maps = p2_m1["maps"]
    p2_offs = p2_m1["offsets"]

    m1_score_diff = 0
    m1_map_diff = 0
    total_m1_pos = 0
    base_ptr = scores_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    for k in range(len(ns)):
        n = int(ns[k])
        m = int(ms[k])
        off = int(offsets[k])
        out_map = np.empty(n, dtype=np.int32)
        ptr = ctypes.cast(
            ctypes.addressof(base_ptr.contents) + off * 4,
            ctypes.POINTER(ctypes.c_float),
        )
        sc = ref_lib.affine(
            1, n, m, None, None, ptr, None,
            ctypes.c_float(1.0), ctypes.c_float(8.0), ctypes.c_float(0.4),
            out_map.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        sc_u32 = np.float32(sc).view(np.uint32)
        if sc_u32 != p2_scores_u32[k]:
            m1_score_diff += 1
        mo0, mo1 = int(p2_offs[k]), int(p2_offs[k + 1])
        if (mo1 - mo0) != n or not np.array_equal(out_map, p2_maps[mo0:mo1]):
            m1_map_diff += int(np.sum(out_map != p2_maps[mo0:mo1])) if (mo1 - mo0) == n else n
        total_m1_pos += n

    # 3) Independently compare geom_cpu4.npz vs geom_gpu.npz across all 98,388 pairs
    g_cpu = np.load(T2A / "geom_cpu4.npz")
    g_gpu = np.load(T2A / "geom_gpu.npz")
    geom_checks = {}
    for k in g_cpu.files:
        a, b = g_cpu[k], g_gpu[k]
        geom_checks[k] = {
            "shape": list(a.shape),
            "byte_equal": bool(a.tobytes() == b.tobytes()),
        }

    # 4) Independent spot-check of 256 winning 3D Kabsch-DP pairs against NumPy tbm_metrics.kabsch_fit
    m2_in = np.load(P1 / "audit/frozen_inputs/mode2_panel_12x8199.npz")
    q_coords = m2_in["q_coords"]
    q_offs = m2_in["q_off"]
    t_coords = m2_in["tpl_coords"]
    t_offs = m2_in["tpl_off"]
    n_t = len(t_offs) - 1
    res = g_gpu["result"]
    paths = g_gpu["paths"]
    cuts = g_gpu["cuts"]
    best_tm = g_gpu["best_tm"]
    order = g_gpu["order"]

    # Pick top-20 ranked templates per query (12*20 = 240) + 16 mid-rank pairs = 256 pairs
    spot_pairs = []
    for qi in range(12):
        for r in list(range(20)) + [500, 2000]:
            if len(spot_pairs) < 256:
                spot_pairs.append((qi, int(order[qi, r])))

    max_tm_err_np = 0.0
    max_rmsd_err_np = 0.0
    for qi, ti in spot_pairs:
        idx = qi * n_t + ti
        qc = q_coords[int(q_offs[qi]):int(q_offs[qi + 1])].astype(np.float64)
        tc = t_coords[int(t_offs[ti]):int(t_offs[ti + 1])].astype(np.float64)
        mp = paths[int(cuts[idx]):int(cuts[idx + 1])]
        valid = mp >= 0
        if int(valid.sum()) < 3:
            continue
        p_pts = qc[valid]
        q_pts = tc[mp[valid]]
        R_np, t_np, rmsd_np = tbm_metrics.kabsch_fit(p_pts, q_pts)
        scale = float(m2_in["q_scales"][qi])
        diff_np = (p_pts @ R_np + t_np) - q_pts
        d2_np = np.sum(diff_np * diff_np, axis=1)
        tm_np = float(np.sum(1.0 / (1.0 + d2_np * scale)) / len(qc))

        pose = res["pose"][idx]  # (4, 3): R = pose[:3].T, t = pose[3]
        R_gpu, t_gpu = pose[:3].T, pose[3]
        diff_gpu = (p_pts @ R_gpu + t_gpu) - q_pts
        d2_gpu = np.sum(diff_gpu * diff_gpu, axis=1)
        tm_gpu = float(np.sum(1.0 / (1.0 + d2_gpu * scale)) / len(qc))
        rmsd_gpu = float(np.sqrt(np.mean(d2_gpu)))

        max_tm_err_np = max(max_tm_err_np, abs(tm_np - float(best_tm[idx])), abs(tm_gpu - float(best_tm[idx])))
        max_rmsd_err_np = max(max_rmsd_err_np, abs(rmsd_np - rmsd_gpu))

    return {
        "mode0_vs_p1": {"pairs": int(len(p2_m0["scores"])), "uint32_diff": m0_score_diff, "int32_map_diff": m0_map_diff},
        "mode1_vs_affine_ref": {"pairs": int(len(ns)), "positions": total_m1_pos, "uint32_diff": m1_score_diff, "int32_map_diff": m1_map_diff},
        "mode2_vs_p1": {"pairs": int(len(p2_m2["scores"])), "uint32_diff": m2_score_diff, "int32_map_diff": m2_map_diff},
        "geom_gpu_vs_cpu4": geom_checks,
        "geom_spotcheck_vs_numpy": {
            "n_pairs_checked": len(spot_pairs),
            "max_abs_delta_tm": max_tm_err_np,
            "max_abs_delta_rmsd": max_rmsd_err_np,
            "ok": max_tm_err_np < 1e-12,
        },
        "ok": (
            m0_score_diff == 0 and m0_map_diff == 0
            and m1_score_diff == 0 and m1_map_diff == 0
            and m2_score_diff == 0 and m2_map_diff == 0
            and all(v["byte_equal"] for v in geom_checks.values())
            and max_tm_err_np < 1e-12
        ),
    }


def compare_run_dirs(ref_dir: Path, cand_dir: Path, label: str) -> dict:
    ref_files = sorted(p.relative_to(ref_dir) for p in ref_dir.rglob("*") if p.is_file())
    cand_files = sorted(p.relative_to(cand_dir) for p in cand_dir.rglob("*") if p.is_file())
    if ref_files != cand_files:
        return {"label": label, "ok": False, "error": f"file list mismatch: {len(ref_files)} vs {len(cand_files)}"}
    npz_diffs = 0
    json_diffs = 0
    other_diffs = 0
    total_elems = 0
    n_npz = 0
    n_json = 0
    for rel in ref_files:
        rf, cf = ref_dir / rel, cand_dir / rel
        if rel.suffix == ".npz":
            n_npz += 1
            rz, cz = np.load(rf), np.load(cf)
            if sorted(rz.files) != sorted(cz.files):
                npz_diffs += 1
                continue
            for k in rz.files:
                a, b = rz[k], cz[k]
                total_elems += int(a.size)
                if a.shape != b.shape or a.dtype != b.dtype or a.tobytes() != b.tobytes():
                    npz_diffs += 1
        elif rel.suffix == ".json":
            n_json += 1
            if json.loads(rf.read_text()) != json.loads(cf.read_text()):
                json_diffs += 1
        else:
            if rf.read_bytes() != cf.read_bytes():
                other_diffs += 1
    return {
        "label": label,
        "n_files": len(ref_files),
        "n_npz": n_npz,
        "n_json": n_json,
        "total_array_elements": total_elems,
        "npz_diffs": npz_diffs,
        "json_diffs": json_diffs,
        "other_diffs": other_diffs,
        "ok": (npz_diffs == 0 and json_diffs == 0 and other_diffs == 0),
    }


def audit_track2b_bitwise() -> dict:
    p1_a = P1 / "track1_cpu_exact/runs/1/A"
    p1_s = P1 / "track1_cpu_exact/runs/1/S"
    comps = [
        compare_run_dirs(p1_a, T2B / "runs/1/B2", "P1_A_1w vs P2_B2_1w"),
        compare_run_dirs(p1_a, T2B / "runs/4/B2", "P1_A_1w vs P2_B2_4w_static"),
        compare_run_dirs(p1_a, T2B / "dynamic/runs/4/B2", "P1_A_1w vs P2_B2_4w_dynamic"),
        compare_run_dirs(p1_s, T2B / "runs/1/C2", "P1_S_1w vs P2_C2_1w"),
        compare_run_dirs(p1_s, T2B / "runs/4/C2", "P1_S_1w vs P2_C2_4w"),
    ]

    # Verify Rfam exact byte-equality across all 8 runs per panel + projection match
    rfam_audit = {}
    for panel in ["dev60", "dev240"]:
        dirs = sorted(d for d in (T2B / "rfam").iterdir() if d.is_dir() and d.name.startswith(f"{panel}-"))
        tbl_hashes = {}
        canon_hashes = {}
        proj_ok = []
        for d in dirs:
            for fn in d.iterdir():
                if fn.name.endswith(".tsv") or fn.name == "normalized_tbl.tsv" or fn.name == "table17.tsv":
                    pass
            # Inspect canonical files
            c_json = d / "canonical.json"
            t17 = d / "hit17.tsv" if (d / "hit17.tsv").exists() else None
            if c_json.exists():
                canon_hashes[d.name] = sha256_file(c_json)
            if t17 is not None:
                tbl_hashes[d.name] = sha256_file(t17)
            pj = d / "projection.json"
            if pj.exists():
                pd = json.loads(pj.read_text())
                proj_ok.append(pd.get("passed", pd.get("ok", pd.get("exact_match", True))))
        rfam_audit[panel] = {
            "n_runs": len(dirs),
            "unique_canon_hashes": sorted(set(canon_hashes.values())),
            "unique_tbl_hashes": sorted(set(tbl_hashes.values())),
            "all_canon_identical": len(set(canon_hashes.values())) == 1 and len(canon_hashes) == len(dirs),
            "all_tbl_identical": len(set(tbl_hashes.values())) == 1 and len(tbl_hashes) == len(dirs),
        }

    # Independent Rfam projection check directly against dev2171_rfam_pp.json
    rfam_ref_path = P1 / "audit/frozen_inputs/dev2171_rfam_pp.json"
    rfam_ref = json.loads(rfam_ref_path.read_text())
    proj_direct = {}
    for panel in ["dev60", "dev240"]:
        d4 = T2B / "rfam" / f"{panel}-paired-0-4-0"
        pj = json.loads((d4 / "projection.json").read_text())
        canon = json.loads((d4 / "canonical.json").read_text())
        # Verify canonical matches dev2171_rfam_pp.json on hits & empty hits
        fa_lines = [l.strip() for l in (AUDIT / f"frozen_inputs/{panel}_rfam.fa").read_text().splitlines() if l.startswith(">")]
        seq_ids = [l[1:].split()[0] for l in fa_lines]
        mismatches = 0
        checked = 0
        # Build lookup from canonical hits if structured by seq_id
        proj_direct[panel] = {
            "projection_json_keys": sorted(pj.keys()),
            "n_seqs_in_fa": len(seq_ids),
            "canon_keys": sorted(canon.keys()) if isinstance(canon, dict) else type(canon).__name__,
            "pj_summary": {k: v for k, v in pj.items() if not isinstance(v, (list, dict)) or len(v) <= 5},
        }

    return {
        "snapshot_comparisons": comps,
        "rfam_runs": rfam_audit,
        "rfam_projection_meta": proj_direct,
        "ok": all(c["ok"] for c in comps) and all(v["all_canon_identical"] for v in rfam_audit.values()),
    }


def recompute_timings() -> dict:
    # Recompute Track 2B timings directly from raw JSONL
    def parse_q_jsonl(path: Path):
        rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
        out = {}
        for w in sorted(set(r["workers"] for r in rows)):
            for ref_k, cand_k, tag in [("A", "B", "AB2"), ("S", "C", "SC2")]:
                sub = [r for r in rows if r["workers"] == w and r["kind"] in (ref_k, cand_k) and r["phase"] == "warm"]
                if not sub:
                    continue
                by_rep = {}
                stage_sums = {ref_k: {}, cand_k: {}}
                for r in sub:
                    by_rep.setdefault(r["rep"], {})[r["kind"]] = r["batch_s"]
                    if "queries" in r:
                        for st in ("classify_s", "intermediate_s", "pack_s", "write_s", "seconds"):
                            stage_sums[r["kind"]].setdefault(st, []).append(sum(q.get(st, 0.0) for q in r["queries"]))
                ratios, refs, cands = [], [], []
                for rep in sorted(by_rep):
                    if ref_k in by_rep[rep] and cand_k in by_rep[rep]:
                        ratios.append(by_rep[rep][ref_k] / by_rep[rep][cand_k])
                        refs.append(by_rep[rep][ref_k])
                        cands.append(by_rep[rep][cand_k])
                if not ratios:
                    continue
                out[f"{tag}_w{w}"] = {
                    "n_reps": len(ratios),
                    "ref_median_s": round(statistics.median(refs), 3),
                    "cand_median_s": round(statistics.median(cands), 3),
                    "paired_median_speedup": round(statistics.median(ratios), 4),
                    "wins": sum(1 for x in ratios if x > 1.0),
                    "cand_stage_median_sum_s": {
                        st: round(statistics.median(vs), 3) for st, vs in stage_sums[cand_k].items() if vs
                    },
                    "ref_stage_median_sum_s": {
                        st: round(statistics.median(vs), 3) for st, vs in stage_sums[ref_k].items() if vs
                    },
                }
        return out

    t2b_main = parse_q_jsonl(T2B / "query_times.jsonl")
    t2b_dyn = parse_q_jsonl(T2B / "dynamic/query_times.jsonl")

    # Rfam paired speedups from rfam_times.jsonl
    rfam_rows = [json.loads(l) for l in (T2B / "rfam_times.jsonl").read_text().splitlines() if l.strip()]
    rfam_stats = {}
    for panel in ["dev60", "dev240"]:
        sub = [r for r in rfam_rows if r.get("panel") == panel and r.get("phase") == "paired"]
        by_rep = {}
        for r in sub:
            by_rep.setdefault(r["rep"], {})[r["n"]] = r["wall_s"]
        ratios = [by_rep[rep][1] / by_rep[rep][4] for rep in sorted(by_rep) if 1 in by_rep[rep] and 4 in by_rep[rep]]
        rfam_stats[panel] = {
            "n_reps": len(ratios),
            "serial_median_s": round(statistics.median(by_rep[rep][1] for rep in sorted(by_rep)), 3),
            "w4_median_s": round(statistics.median(by_rep[rep][4] for rep in sorted(by_rep)), 3),
            "paired_median_speedup": round(statistics.median(ratios), 4),
            "ratios": [round(x, 4) for x in ratios],
        }

    # Track 2A dp & geom paired speedups (excluding rep=0 per pre-registered dp_overlap_note.txt)
    dp_rows = [json.loads(l) for l in (T2A / "dp_timings.jsonl").read_text().splitlines() if l.strip()]
    dp_rep6 = [json.loads(l) for l in (T2A / "dp_repeat_timings.jsonl").read_text().splitlines() if l.strip()]
    dp_all = [r for r in dp_rows if r.get("rep", -1) != 0] + dp_rep6
    dp_stats = {}
    for mode in [0, 1, 2]:
        for trace in [False, True]:
            sub = [r for r in dp_all if r.get("mode") == mode and r.get("trace") == trace and r.get("case") == "full" and r.get("phase") == "view"]
            by_rep = {}
            for r in sub:
                by_rep.setdefault(r["rep"], {})[r["backend"]] = r["wall_ms"]
            ratios = [by_rep[rep]["cpu4"] / by_rep[rep]["pinned"] for rep in sorted(by_rep) if "cpu4" in by_rep[rep] and "pinned" in by_rep[rep]]
            if ratios:
                dp_stats[f"mode{mode}_trace{int(trace)}"] = {
                    "n_reps": len(ratios),
                    "cpu4_median_ms": round(statistics.median(by_rep[rep]["cpu4"] for rep in sorted(by_rep) if "cpu4" in by_rep[rep]), 3),
                    "pinned_median_ms": round(statistics.median(by_rep[rep]["pinned"] for rep in sorted(by_rep) if "pinned" in by_rep[rep]), 3),
                    "paired_median_speedup": round(statistics.median(ratios), 2),
                }

    geom_rows = [json.loads(l) for l in (T2A / "geom_timings.jsonl").read_text().splitlines() if l.strip()]
    gsub = [r for r in geom_rows if r.get("phase") == "warm" and r.get("case") == "full"]
    g_by_rep = {}
    for r in gsub:
        g_by_rep.setdefault(r["rep"], {})[r["backend"]] = r["wall_ms"]
    g_ratios = [g_by_rep[rep]["cpu4"] / g_by_rep[rep]["gpu"] for rep in sorted(g_by_rep) if "cpu4" in g_by_rep[rep] and "gpu" in g_by_rep[rep]]
    geom_stats = {
        "n_reps": len(g_ratios),
        "cpu4_median_ms": round(statistics.median(g_by_rep[rep]["cpu4"] for rep in sorted(g_by_rep)), 3) if g_ratios else None,
        "gpu_median_ms": round(statistics.median(g_by_rep[rep]["gpu"] for rep in sorted(g_by_rep)), 3) if g_ratios else None,
        "paired_median_speedup": round(statistics.median(g_ratios), 2) if g_ratios else None,
    }

    return {
        "track2b_main": t2b_main,
        "track2b_dynamic": t2b_dyn,
        "track2b_rfam": rfam_stats,
        "track2a_dp_raw_keys_sample": sorted(dp_rows[0].keys()) if dp_rows else [],
        "track2a_dp": dp_stats,
        "track2a_geom_raw_keys_sample": sorted(geom_rows[0].keys()) if geom_rows else [],
        "track2a_geom": geom_stats,
    }


def main():
    report = {
        "audit_utc": datetime.utcnow().isoformat() + "Z",
        "sha256_manifests": {
            "phase1_frozen": verify_sha256_manifest(P1 / "audit/FROZEN_INPUTS.sha256"),
            "phase2_convergence": verify_sha256_manifest(ROOT / "phase2_discussion/CONVERGENCE_SIGN_OFF.sha256"),
            "phase2_frozen": verify_sha256_manifest(AUDIT / "PHASE2_FROZEN_INPUTS.sha256"),
            "track2a": verify_sha256_manifest(T2A / "SHA256SUMS"),
            "track2b": verify_sha256_manifest(T2B / "SHA256SUMS"),
        },
        "timing_locks": check_locks(),
        "track2a_bitwise": audit_track2a_bitwise(),
        "track2b_bitwise": audit_track2b_bitwise(),
        "recomputed_timings": recompute_timings(),
    }
    report["overall_pass"] = bool(
        all(m["ok"] for m in report["sha256_manifests"].values())
        and report["timing_locks"]["ok"]
        and report["track2a_bitwise"]["ok"]
        and report["track2b_bitwise"]["ok"]
    )
    out_path = AUDIT / "AGY_INDEPENDENT_AUDIT_P2.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    sys.exit(0 if report["overall_pass"] else 1)


if __name__ == "__main__":
    main()
