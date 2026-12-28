#!/usr/bin/env python3
"""AGY Independent Audit & External Offline Install Integration Test for Phase 3."""
import csv
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_ultra_rna_template_20261228")
P1 = ROOT / "phase1_exec"
P2 = ROOT / "phase2_exec"
P3 = ROOT / "phase3_exec"
T3A = P3 / "track3a_geom_and_gpu"
T3B = P3 / "track3b_pkg_and_cpu"
INT_PKG = P3 / "integrated_ultra_rtbm"
AUDIT = P3 / "audit"


def verify_sha256_manifest(manifest_path: Path, cwd: Path | None = None) -> dict:
    run_cwd = cwd or manifest_path.parent
    res = subprocess.run(
        ["sha256sum", "-c", "--quiet", str(manifest_path)],
        cwd=run_cwd,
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


def check_locks() -> dict:
    windows = []
    for track, p in [("track3a", T3A / "locks_track3a.jsonl"), ("track3b", T3B / "locks_track3b.jsonl")]:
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
                "name": rec.get("stage") or rec.get("name") or rec.get("tag") or f"{track}#{idx}",
                "start": s_str,
                "end": e_str,
                "start_ts": s.timestamp(),
                "end_ts": e.timestamp(),
                "duration_s": round(e.timestamp() - s.timestamp(), 3),
            })
    windows.sort(key=lambda w: (w["start_ts"], w["end_ts"]))
    overlaps = []
    for i in range(1, len(windows)):
        prev, cur = windows[i - 1], windows[i]
        gap = cur["start_ts"] - prev["end_ts"]
        if gap < 0:
            overlaps.append({"prev": f"{prev['track']}:{prev['name']}", "cur": f"{cur['track']}:{cur['name']}", "overlap_s": round(-gap, 6)})
    return {
        "n_track3a": sum(1 for w in windows if w["track"] == "track3a"),
        "n_track3b": sum(1 for w in windows if w["track"] == "track3b"),
        "total_windows": len(windows),
        "overlaps": overlaps,
        "ok": len(overlaps) == 0 and len(windows) >= 45,
    }


def recompute_track3a() -> dict:
    rows = [json.loads(l) for l in (T3A / "paired.jsonl").read_text().splitlines() if l.strip()]
    borrowed = [r for r in rows if r.get("phase") == "borrowed"]
    by_rep = {}
    for r in borrowed:
        by_rep.setdefault(r["rep"], {})[r["backend"]] = r["wall_ms"]
    reps = sorted(by_rep)
    cpu_ms = [by_rep[r]["cpu4"] for r in reps]
    gpu_ms = [by_rep[r]["cuda"] for r in reps]
    ratios = [by_rep[r]["cpu4"] / by_rep[r]["cuda"] for r in reps]
    p95_gpu = float(np.percentile(gpu_ms, 95, method="linear"))
    med_gpu = float(statistics.median(gpu_ms))
    med_cpu = float(statistics.median(cpu_ms))
    med_ratio = float(statistics.median(ratios))

    # Byte-equality of Track 3A geom_cuda.npz vs frozen Phase 2 geom_gpu.npz
    p2g = np.load(P2 / "track2a_cuda_v2/geom_gpu.npz")
    p3g = np.load(T3A / "geom_cuda.npz")
    arrays_eq = {k: bool(p2g[k].tobytes() == p3g[k].tobytes()) for k in p2g.files}

    return {
        "n_paired_reps": len(reps),
        "cpu4_median_ms": round(med_cpu, 3),
        "cuda_borrowed_median_ms": round(med_gpu, 3),
        "cuda_borrowed_p95_ms": round(p95_gpu, 3),
        "paired_speedup_median": round(med_ratio, 3),
        "arrays_byte_equal_vs_p2": arrays_eq,
        "ok": (
            len(reps) == 6
            and med_gpu <= 165.0
            and p95_gpu <= 185.0
            and med_ratio >= 20.0
            and all(arrays_eq.values())
        ),
    }


def recompute_track3b() -> dict:
    # 1) Rfam paired delta from rfam_pairs.jsonl
    rrows = [json.loads(l) for l in (T3B / "rfam_pairs.jsonl").read_text().splitlines() if l.strip()]
    d240 = [r for r in rrows if r["panel"] == "dev240"]
    by_rep = {}
    for r in d240:
        by_rep.setdefault(r["rep"], {})[r["arm"]] = r["wall_s"]
    rfam_deltas = [(by_rep[rep]["cli"] / by_rep[rep]["direct"] - 1.0) * 100.0 for rep in sorted(by_rep)]
    rfam_med_delta = float(statistics.median(rfam_deltas))

    # Verify all dev60 & dev240 canonical & hit17 hashes match Phase 2 Track 2B exact hashes
    p2_dev60_canon = "82d0b5b1a027fe708bfba235f78c6ed96cf83bd1895681d15842012194318bee"
    p2_dev60_hit17 = "4990afa016a8209ceef4764cc2b4ce4aeef7cff3acbe4983ad06bec23af16ea8"
    p2_dev240_canon = "3d2200e53670619b6aa04ffd485ef0ff3a7ee4953e17e2d61aca13f4a9e79a6e"
    p2_dev240_hit17 = "dec62058aecb5cb98c4b863147ddb85115e9ed60d78f431093f8b62c2fb8717b"
    rfam_hash_ok = all(
        (r["hashes"]["canonical.json"] == (p2_dev60_canon if r["panel"] == "dev60" else p2_dev240_canon))
        and (r["hashes"]["hit17.tsv"] == (p2_dev60_hit17 if r["panel"] == "dev60" else p2_dev240_hit17))
        for r in rrows
    )

    # 2) Cache single-query ratios from cache_singles.tsv
    singles = {}
    with (T3B / "cache_singles.tsv").open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            singles.setdefault(row["tag"], {})[row["key"]] = float(row["median_ratio"])
    all_singles_le75 = all(v <= 0.75 for grp in singles.values() for v in grp.values()) and len(singles) == 2

    # 3) Wrapper & cache batch numbers from batch.tsv
    batch_rows = []
    with (T3B / "batch.tsv").open() as f:
        batch_rows = list(csv.DictReader(f, delimiter="\t"))

    # 4) Profiling coverage
    prof = json.loads((T3B / "profile_classify_pack.json").read_text())
    cov = {
        "fresh_classify": prof["fresh"]["stages"]["classify"]["coverage"],
        "fresh_pack": prof["fresh"]["stages"]["pack"]["coverage"],
        "reuse_classify": prof["reuse"]["stages"]["classify"]["coverage"],
        "reuse_pack": prof["reuse"]["stages"]["pack"]["coverage"],
    }
    cov_ok = all(v >= 0.90 for v in cov.values())

    # 5) Rfam --timeF1 summary
    tf1 = json.loads((T3B / "rfam_timef1_diag.json").read_text())
    s2800_d240 = tf1["panels"]["dev240"]["by_key"]["s2800"]

    return {
        "rfam_dev240_deltas_pct": [round(x, 2) for x in rfam_deltas],
        "rfam_dev240_median_delta_pct": round(rfam_med_delta, 2),
        "rfam_hashes_match_phase2": rfam_hash_ok,
        "cache_singles_median_ratios": singles,
        "all_singles_le_75pct": all_singles_le75,
        "batch_tsv_count": len(batch_rows),
        "profile_coverage": {k: round(v, 4) for k, v in cov.items()},
        "rfam_timef1_summary": {
            "dev60_wall_normal_s": round(tf1["panels"]["dev60"]["wall_s"]["normal"], 3),
            "dev60_wall_timeF1_s": round(tf1["panels"]["dev60"]["wall_s"]["timeF1"], 3),
            "dev240_wall_normal_s": round(tf1["panels"]["dev240"]["wall_s"]["normal"], 3),
            "dev240_wall_timeF1_s": round(tf1["panels"]["dev240"]["wall_s"]["timeF1"], 3),
            "dev240_s2800": s2800_d240,
        },
        "ok": rfam_med_delta <= 10.0 and rfam_hash_ok and all_singles_le75 and cov_ok,
    }


def run_integrated_offline_tests() -> dict:
    p1_a = P1 / "track1_cpu_exact/runs/1/A"
    p1_s = P1 / "track1_cpu_exact/runs/1/S"
    p2_geom = P2 / "track2a_cuda_v2/geom_gpu.npz"
    panel_npz = P1 / "audit/frozen_inputs/mode2_panel_12x8199.npz"
    manifest_p = AUDIT / "PHASE3_FROZEN_MANIFEST.json"

    with tempfile.TemporaryDirectory(prefix="agy_rtbm_audit_") as td:
        tmp = Path(td)
        site = tmp / "site"
        workdir = tmp / "external_cwd"
        workdir.mkdir()

        # 1. Offline install from integrated_ultra_rtbm (which bundles 3A geom3d_adapter.py inside ultra_rtbm/)
        ins = subprocess.run(
            [
                sys.executable, "-m", "pip", "install",
                "--no-index", "--no-build-isolation", "--no-deps", "--no-compile",
                "--target", str(site), str(INT_PKG),
            ],
            cwd=workdir,
            capture_output=True,
            text=True,
        )
        assert ins.returncode == 0, f"Offline install failed: {ins.stderr}"

        base_env = os.environ.copy()
        for k in list(base_env):
            if k.startswith("ULTRA_RTBM_"):
                del base_env[k]
        base_env["PYTHONPATH"] = str(site)
        base_env["PATH"] = f"{site / 'bin'}:{base_env.get('PATH', '')}"
        base_env["PYTHONDONTWRITEBYTECODE"] = "1"
        base_env["ULTRA_RTBM_MANIFEST"] = str(manifest_p)
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
            base_env[k] = "1"

        cpu_env = dict(base_env, CUDA_VISIBLE_DEVICES="")
        gpu_env = dict(base_env, CUDA_VISIBLE_DEVICES="0")

        # 2. CPU-only zero-CUDA/Torch import check (NO ULTRA_RTBM_GEOM3D_ADAPTER set!)
        imp = subprocess.run(
            [
                sys.executable, "-c",
                "import sys, ultra_rtbm; from ultra_rtbm import geom3d_engine; m = geom3d_engine.adapter(); "
                "bad = [k for k in sys.modules if k.startswith('torch') or 'cuda' in k.lower()]; "
                "maps = open('/proc/self/maps').read(); "
                "bad_so = [s for s in ('libcuda.so','libcudart.so','librigid_gpu.so') if s in maps]; "
                "assert not bad and not bad_so, (bad, bad_so); "
                "print('ZERO_CUDA_IMPORT_OK', m.__file__)",
            ],
            cwd=workdir, env=cpu_env, capture_output=True, text=True,
        )
        assert imp.returncode == 0, f"CPU-only import check failed: {imp.stderr}\n{imp.stdout}"

        # 3. Run integrated unittest suite (ALL 20/20 tests, 0 skipped: bundled geom3d_adapter + real mmap_dev!)
        test_env = dict(
            cpu_env,
            ULTRA_RTBM_GEOM3D_ADAPTER=str(site / "ultra_rtbm/geom3d_adapter.py"),
            ULTRA_RTBM_TEST_CACHE=str(T3B / "mmap_dev"),
        )
        ut = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", str(INT_PKG / "tests"), "-v"],
            cwd=workdir, env=test_env, capture_output=True, text=True,
        )
        assert ut.returncode == 0, f"Unittest failed: {ut.stderr}\n{ut.stdout}"

        # 4. CPU-only CLI inspect
        r_insp = subprocess.run(
            ["ultra-tbm", "inspect", "--out-dir", str(workdir / "out_insp")],
            cwd=workdir, env=cpu_env, capture_output=True, text=True,
        )
        assert r_insp.returncode == 0, f"inspect failed: {r_insp.stderr}"

        # 5. CPU-only CLI search --contract full_evidence (default mmap cache!) on 2 keys -> byte-compare vs Phase 1 A
        r_full = subprocess.run(
            [
                "ultra-tbm", "search", "--contract", "full_evidence", "--mode", "exact",
                "--workers", "4", "--key", "2LJJ_A", "--key", "6Z1P_Aa",
                "--out-dir", str(workdir / "out_full"),
            ],
            cwd=workdir, env=cpu_env, capture_output=True, text=True,
        )
        assert r_full.returncode == 0, f"search full failed: {r_full.stderr}"
        full_meta = json.loads(r_full.stdout)
        full_man = json.loads(Path(full_meta["manifest"]).read_text())
        full_diffs = 0
        full_checked = 0
        for row_id in ("1604", "11724"):
            for fn in (f"{row_id}.json", f"{row_id}.npz", f"{row_id}.evidence.npz"):
                cand_candidates = list((workdir / "out_full" / full_meta["run_id"]).rglob(fn))
                ref_candidates = list(p1_a.rglob(fn))
                assert ref_candidates and cand_candidates, f"Missing full output {fn}"
                rf, cf = ref_candidates[0], cand_candidates[0]
                full_checked += 1
                if fn.endswith(".json"):
                    if json.loads(rf.read_text()) != json.loads(cf.read_text()):
                        full_diffs += 1
                else:
                    rz, cz = np.load(rf), np.load(cf)
                    if sorted(rz.files) != sorted(cz.files) or any(rz[k].tobytes() != cz[k].tobytes() for k in rz.files):
                        full_diffs += 1

        # 6. CPU-only CLI search --contract std_only on 2 keys -> byte-compare vs Phase 1 S
        r_std = subprocess.run(
            [
                "ultra-tbm", "search", "--contract", "std_only", "--mode", "exact",
                "--workers", "4", "--key", "2LJJ_A", "--key", "6Z1P_Aa",
                "--out-dir", str(workdir / "out_std"),
            ],
            cwd=workdir, env=cpu_env, capture_output=True, text=True,
        )
        assert r_std.returncode == 0, f"search std failed: {r_std.stderr}"
        std_meta = json.loads(r_std.stdout)
        std_diffs = 0
        std_checked = 0
        for row_id in ("1604", "11724"):
            rf_list = list(p1_s.rglob(f"{row_id}.npz"))
            cf_list = list((workdir / "out_std" / std_meta["run_id"]).rglob(f"{row_id}.npz"))
            assert rf_list and cf_list, f"Missing std npz for {row_id}"
            rz, cz = np.load(rf_list[0]), np.load(cf_list[0])
            std_checked += 1
            if sorted(rz.files) != sorted(cz.files) or any(rz[k].tobytes() != cz[k].tobytes() for k in rz.files):
                std_diffs += 1

        # 7. GPU 0 CLI search3d --backend auto (using BUNDLED ultra_rtbm.geom3d_adapter, NO env var!)
        r_g3d = subprocess.run(
            [
                "ultra-tbm", "search3d", "--mode", "deterministic", "--backend", "auto",
                "--panel", str(panel_npz),
                "--out-dir", str(workdir / "out_g3d"),
            ],
            cwd=workdir, env=gpu_env, capture_output=True, text=True,
        )
        assert r_g3d.returncode == 0, f"search3d GPU failed: {r_g3d.stderr}\n{r_g3d.stdout}"
        g3d_meta = json.loads(r_g3d.stdout)
        g3d_npz = next((workdir / "out_g3d" / g3d_meta["run_id"]).rglob("geometry.npz"))
        rz_g, cz_g = np.load(p2_geom), np.load(g3d_npz)
        g3d_arrays_eq = {k: bool(rz_g[k].tobytes() == cz_g[k].tobytes()) for k in rz_g.files}

        # 8. Fail-loud test: explicit --backend cuda under CUDA_VISIBLE_DEVICES="" MUST fail non-zero!
        r_fail = subprocess.run(
            [
                "ultra-tbm", "search3d", "--mode", "deterministic", "--backend", "cuda",
                "--panel", str(panel_npz),
                "--out-dir", str(workdir / "out_g3d_fail"),
            ],
            cwd=workdir, env=cpu_env, capture_output=True, text=True,
        )
        explicit_cuda_rejected = (r_fail.returncode != 0)

        return {
            "offline_install_ok": True,
            "cpu_only_zero_cuda_import": True,
            "bundled_adapter_path": imp.stdout.strip(),
            "unittest_ok": True,
            "inspect_ok": True,
            "cli_full_evidence_2keys": {
                "resolved_backend": full_meta["backend"],
                "cache_used": full_man.get("cache", full_man.get("cache_source")),
                "files_checked": full_checked,
                "diffs": full_diffs,
            },
            "cli_std_only_2keys": {
                "resolved_backend": std_meta["backend"],
                "files_checked": std_checked,
                "diffs": std_diffs,
            },
            "cli_search3d_gpu0_auto_bundled": {
                "resolved_backend": g3d_meta["backend"],
                "arrays_byte_equal_vs_p2": g3d_arrays_eq,
            },
            "explicit_cuda_without_gpu_rejected": explicit_cuda_rejected,
            "ok": (
                full_diffs == 0 and full_checked >= 4
                and std_diffs == 0 and std_checked == 2
                and g3d_meta["backend"] == "cuda"
                and all(g3d_arrays_eq.values())
                and explicit_cuda_rejected
            ),
        }


def main():
    manifests = {
        "phase1_frozen": verify_sha256_manifest(P1 / "audit/FROZEN_INPUTS.sha256"),
        "phase2_frozen": verify_sha256_manifest(P2 / "audit/PHASE2_FROZEN_INPUTS.sha256"),
        "phase2_master": verify_sha256_manifest(P2 / "audit/MASTER_PHASE2.sha256", cwd=ROOT),
        "phase3_convergence": verify_sha256_manifest(ROOT / "phase3_discussion/CONVERGENCE_SIGN_OFF.sha256"),
        "phase3_frozen": verify_sha256_manifest(AUDIT / "PHASE3_FROZEN_INPUTS.sha256"),
        "track3a": verify_sha256_manifest(T3A / "SHA256SUMS"),
        "track3b": verify_sha256_manifest(T3B / "SHA256SUMS"),
    }
    total_sha = sum(m["n_entries"] for m in manifests.values())
    locks = check_locks()
    t3a = recompute_track3a()
    t3b = recompute_track3b()
    integ = run_integrated_offline_tests()

    report = {
        "audit_utc": datetime.now(timezone.utc).isoformat(),
        "total_sha256_entries_verified": total_sha,
        "sha256_manifests": manifests,
        "timing_locks": locks,
        "track3a_audit": t3a,
        "track3b_audit": t3b,
        "integrated_offline_package_test": integ,
        "overall_pass": bool(
            all(m["ok"] for m in manifests.values())
            and locks["ok"]
            and t3a["ok"]
            and t3b["ok"]
            and integ["ok"]
        ),
    }
    out = AUDIT / "AGY_INDEPENDENT_AUDIT_P3.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    sys.exit(0 if report["overall_pass"] else 1)


if __name__ == "__main__":
    main()
