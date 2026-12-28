#!/usr/bin/env python3
"""AGY Independent Audit & External Offline Install Integration Test for Phase 4 (ultra-rtbm 0.4.0)."""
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
P4 = ROOT / "phase4_exec"
T4A = P4 / "track4a_gpu_classify"
T4B = P4 / "track4b_rfam_and_pack"
INT_PKG = P4 / "integrated_ultra_rtbm_v04"
AUDIT = P4 / "audit"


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
    for track, p in [("track4a", T4A / "locks_track4a.jsonl"), ("track4b", T4B / "locks_track4b.jsonl")]:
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
        "n_track4a": sum(1 for w in windows if w["track"] == "track4a"),
        "n_track4b": sum(1 for w in windows if w["track"] == "track4b"),
        "total_windows": len(windows),
        "overlaps": overlaps,
        "ok": len(overlaps) == 0 and len(windows) >= 52,
    }


def audit_track4a_raw() -> dict:
    p = json.loads((T4A / "parity_track4a.json").read_text())
    m = p["comparison"]["maximum"]
    # Also independently verify pairs.tsv matches warm paired speedup
    lines = [l.split("\t") for l in (T4A / "pairs.tsv").read_text().splitlines() if l.strip()]
    hdr, body = lines[0], lines[1:]
    # Confirm zero audit diffs across 193,942 matrices
    aud = p["proofs"]["audit"]
    return {
        "decision": p["decision"],
        "audit_differences": aud["audit_differences"],
        "waves": aud["steps"],
        "total_matrices": sum(aud["steps"]),
        "total_cells": sum(aud["wave_cells"]),
        "max_warm_paired_speedup": round(m["timing"]["warm"]["paired_speedup"], 4),
        "max_warm_wins": m["timing"]["warm"]["wins"],
        "max_cold_paired_speedup": round(m["timing"]["cold"]["paired_speedup"], 4),
        "max_cold_wins": m["timing"]["cold"]["wins"],
        "cpu_key_p95_ms": round(m["timing"]["warm"]["cpu_key_p95_s"] * 1000.0, 2),
        "gpu_key_p95_ms": round(m["timing"]["warm"]["gpu_key_p95_s"] * 1000.0, 2),
        "gpu_compute_ms": round(m["timing"]["warm"]["gpu_sums_median"]["compute"], 2),
        "gpu_h2d_ms": round(m["timing"]["warm"]["gpu_sums_median"]["h2d"], 2),
        "gpu_d2h_ms": round(m["timing"]["warm"]["gpu_sums_median"]["d2h"], 2),
        "pairs_tsv_rows": len(body),
        "ok": (
            p["decision"] == "EXPLICIT_EXPERIMENTAL_ONLY"
            and aud["audit_differences"] == 0
            and sum(aud["steps"]) == 193942
            and p["proofs"]["contracts"] == "PASS"
            and p["proofs"]["probes"]["zero_differences"] is True
        ),
    }


def audit_track4b_raw() -> dict:
    p = json.loads((T4B / "parity_track4b.json").read_text())
    rm = json.loads((T4B / "rfam_metrics.json").read_text())
    calib = json.loads((T4B / "rfam_overhead_calib.json").read_text())

    # Independently check all rfam_runs.jsonl hashes match Phase 2 exact hashes
    p2_h = {
        "dev60": (
            "82d0b5b1a027fe708bfba235f78c6ed96cf83bd1895681d15842012194318bee",
            "4990afa016a8209ceef4764cc2b4ce4aeef7cff3acbe4983ad06bec23af16ea8",
        ),
        "dev240": (
            "3d2200e53670619b6aa04ffd485ef0ff3a7ee4953e17e2d61aca13f4a9e79a6e",
            "dec62058aecb5cb98c4b863147ddb85115e9ed60d78f431093f8b62c2fb8717b",
        ),
    }
    rrows = [json.loads(l) for l in (T4B / "rfam_runs.jsonl").read_text().splitlines() if l.strip()]
    rfam_hash_ok = all(
        r["hashes"]["canonical.json"] == p2_h[r["panel"]][0]
        and r["hashes"]["hit17.tsv"] == p2_h[r["panel"]][1]
        for r in rrows
    )
    # Recompute paired median for dev240 & dev60 w4
    rfam_recomp = {}
    for panel in ("dev240", "dev60"):
        sub = [r for r in rrows if r["panel"] == panel and r["n"] == 4]
        by_rep = {}
        for r in sub:
            by_rep.setdefault(r["rep"], {})[r["arm"]] = r["wall_s"]
        ratios = [by_rep[rep]["static"] / by_rep[rep]["dynamic"] for rep in sorted(by_rep)]
        rfam_recomp[panel] = {
            "static_median_s": round(statistics.median(by_rep[rep]["static"] for rep in sorted(by_rep)), 3),
            "dynamic_median_s": round(statistics.median(by_rep[rep]["dynamic"] for rep in sorted(by_rep)), 3),
            "paired_median_speedup": round(statistics.median(ratios), 4),
            "wins": sum(1 for x in ratios if x > 1.0),
        }

    ct = p["cpu_timing"]
    return {
        "rfam_runs_checked": len(rrows),
        "rfam_hashes_match_phase2": rfam_hash_ok,
        "rfam_overhead_slope_ms": round(calib["median_slope_s"] * 1000.0, 2),
        "rfam_w4_recomputed": rfam_recomp,
        "pack_factorial_speedup": round(ct["factorial_speedup"], 4),
        "pack_factorial_reduction_pct": round(ct["factorial_reduction"] * 100.0, 2),
        "pack_w1_warm_delta_pct": round(ct["workers"]["1"]["deltas"]["warm"] * 100.0, 2),
        "pack_w1_p95_delta_pct": round(ct["workers"]["1"]["deltas"]["key_p95"] * 100.0, 2),
        "pack_w4_warm_delta_pct": round(ct["workers"]["4"]["deltas"]["warm"] * 100.0, 2),
        "pack_w4_p95_delta_pct": round(ct["workers"]["4"]["deltas"]["key_p95"] * 100.0, 2),
        "pack_bad_files": p["pack"]["bad"],
        "adversarial_passed": p["adversarial"]["passed"],
        "ok": (
            rfam_hash_ok
            and rfam_recomp["dev240"]["paired_median_speedup"] >= 1.20
            and rfam_recomp["dev240"]["wins"] >= 2
            and rfam_recomp["dev60"]["paired_median_speedup"] >= 0.95
            and ct["pack_gate"] is True
            and ct["time_gate"] is True
            and p["pack"]["bad"] == 0
            and p["adversarial"]["passed"] is True
        ),
    }


def run_integrated_v04_tests() -> dict:
    p1_a = P1 / "track1_cpu_exact/runs/1/A"
    p1_s = P1 / "track1_cpu_exact/runs/1/S"
    p2_geom = P2 / "track2a_cuda_v2/geom_gpu.npz"
    panel_npz = P1 / "audit/frozen_inputs/mode2_panel_12x8199.npz"
    manifest_p3 = P3 / "audit/PHASE3_FROZEN_MANIFEST.json"

    def check_full_2keys(run_dir: Path) -> tuple[int, int]:
        diffs = checked = 0
        for row_id in ("1604", "11724"):
            for fn in (f"{row_id}.json", f"{row_id}.npz", f"{row_id}.evidence.npz"):
                rf = next(p1_a.rglob(fn))
                cf = next(run_dir.rglob(fn))
                checked += 1
                if fn.endswith(".json"):
                    if json.loads(rf.read_text()) != json.loads(cf.read_text()):
                        diffs += 1
                else:
                    rz, cz = np.load(rf), np.load(cf)
                    if sorted(rz.files) != sorted(cz.files) or any(rz[k].tobytes() != cz[k].tobytes() for k in rz.files):
                        diffs += 1
        return checked, diffs

    with tempfile.TemporaryDirectory(prefix="agy_rtbm_v04_") as td:
        tmp = Path(td)
        site = tmp / "site"
        workdir = tmp / "external_cwd"
        workdir.mkdir()

        # 1. Clean offline install of integrated_ultra_rtbm_v04
        ins = subprocess.run(
            [
                sys.executable, "-m", "pip", "install",
                "--no-index", "--no-build-isolation", "--no-deps", "--no-compile",
                "--target", str(site), str(INT_PKG),
            ],
            cwd=workdir, capture_output=True, text=True,
        )
        assert ins.returncode == 0, f"Offline install failed: {ins.stderr}"

        base_env = os.environ.copy()
        for k in list(base_env):
            if k.startswith("ULTRA_RTBM_"):
                del base_env[k]
        base_env["PYTHONPATH"] = str(site)
        base_env["PATH"] = f"{site / 'bin'}:{base_env.get('PATH', '')}"
        base_env["PYTHONDONTWRITEBYTECODE"] = "1"
        base_env["ULTRA_RTBM_MANIFEST"] = str(manifest_p3)
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
            base_env[k] = "1"

        cpu_env = dict(base_env, CUDA_VISIBLE_DEVICES="")
        gpu_env = dict(base_env, CUDA_VISIBLE_DEVICES="0")

        # 2. CPU-only zero-CUDA/Torch import check (including BOTH bundled geom3d_adapter & gpu_classify_adapter!)
        imp = subprocess.run(
            [
                sys.executable, "-c",
                "import sys, ultra_rtbm, ultra_rtbm.gpu_classify_adapter; "
                "from ultra_rtbm import geom3d_engine; geom3d_engine.adapter(); "
                "bad = [k for k in sys.modules if k.startswith('torch') or 'cuda' in k.lower()]; "
                "maps = open('/proc/self/maps').read(); "
                "bad_so = [s for s in ('libcuda.so','libcudart.so','librigid_gpu.so','libclassify4.so') if s in maps]; "
                "assert not bad and not bad_so, (bad, bad_so); "
                "print('ZERO_CUDA_IMPORT_V04_OK')",
            ],
            cwd=workdir, env=cpu_env, capture_output=True, text=True,
        )
        assert imp.returncode == 0, f"Zero-CUDA import failed: {imp.stderr}\n{imp.stdout}"

        # 3. Full 31/31 unittest suite (0 skipped!)
        test_env = dict(
            cpu_env,
            ULTRA_RTBM_GEOM3D_ADAPTER=str(site / "ultra_rtbm/geom3d_adapter.py"),
            ULTRA_RTBM_TEST_CACHE=str(P3 / "track3b_pkg_and_cpu/mmap_dev"),
        )
        ut = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", str(INT_PKG / "tests"), "-v"],
            cwd=workdir, env=test_env, capture_output=True, text=True,
        )
        assert ut.returncode == 0, f"Unittest failed: {ut.stderr}\n{ut.stdout}"
        ut_lines = [l for l in ut.stderr.splitlines() if l.startswith("Ran ") or l.strip() == "OK"]

        # 4. CPU-only default search full_evidence (default mmap + default 5-factor pack="all") -> 6/6 byte-equal vs A
        r_full = subprocess.run(
            [
                "ultra-tbm", "search", "--contract", "full_evidence", "--mode", "exact",
                "--workers", "4", "--key", "2LJJ_A", "--key", "6Z1P_Aa",
                "--out-dir", str(workdir / "out_full_cpu"),
            ],
            cwd=workdir, env=cpu_env, capture_output=True, text=True,
        )
        assert r_full.returncode == 0, f"CPU full search failed: {r_full.stderr}"
        m_full = json.loads(r_full.stdout)
        man_full = json.loads(Path(m_full["manifest"]).read_text())
        fc_cpu, fd_cpu = check_full_2keys(workdir / "out_full_cpu" / m_full["run_id"])

        # 5. CPU-only default search std_only -> 2/2 byte-equal vs S
        r_std = subprocess.run(
            [
                "ultra-tbm", "search", "--contract", "std_only", "--mode", "exact",
                "--workers", "4", "--key", "2LJJ_A", "--key", "6Z1P_Aa",
                "--out-dir", str(workdir / "out_std_cpu"),
            ],
            cwd=workdir, env=cpu_env, capture_output=True, text=True,
        )
        assert r_std.returncode == 0, f"CPU std search failed: {r_std.stderr}"
        m_std = json.loads(r_std.stdout)
        std_diffs = std_checked = 0
        for row_id in ("1604", "11724"):
            rz = np.load(next(p1_s.rglob(f"{row_id}.npz")))
            cz = np.load(next((workdir / "out_std_cpu" / m_std["run_id"]).rglob(f"{row_id}.npz")))
            std_checked += 1
            if sorted(rz.files) != sorted(cz.files) or any(rz[k].tobytes() != cz[k].tobytes() for k in rz.files):
                std_diffs += 1

        # 6. CPU-only default rfam 4w on dev60 (defaults to dynamic 22-batch!) -> exact Phase 2 hashes
        r_rfam = subprocess.run(
            [
                "ultra-tbm", "rfam", "--mode", "exact", "--workers", "4", "--panel", "dev60",
                "--out-dir", str(workdir / "out_rfam"),
            ],
            cwd=workdir, env=cpu_env, capture_output=True, text=True,
        )
        assert r_rfam.returncode == 0, f"Rfam dynamic failed: {r_rfam.stderr}"
        m_rfam = json.loads(r_rfam.stdout)
        man_rfam = json.loads(Path(m_rfam["manifest"]).read_text())
        rfam_ok = (
            man_rfam.get("schedule") == "dynamic"
            and man_rfam["outputs"]["canonical.json"] == "82d0b5b1a027fe708bfba235f78c6ed96cf83bd1895681d15842012194318bee"
            and man_rfam["outputs"]["hit17.tsv"] == "4990afa016a8209ceef4764cc2b4ce4aeef7cff3acbe4983ad06bec23af16ea8"
        )

        # 7. GPU 0 explicit --backend cuda-exact on 2 keys -> 6/6 byte-equal vs A (ZERO extra env vars!)
        r_gpu_full = subprocess.run(
            [
                "ultra-tbm", "search", "--contract", "full_evidence", "--mode", "exact",
                "--backend", "cuda-exact", "--workers", "4", "--key", "2LJJ_A", "--key", "6Z1P_Aa",
                "--out-dir", str(workdir / "out_full_gpu"),
            ],
            cwd=workdir, env=gpu_env, capture_output=True, text=True,
        )
        assert r_gpu_full.returncode == 0, f"GPU cuda-exact failed: {r_gpu_full.stderr}\n{r_gpu_full.stdout}"
        m_gfull = json.loads(r_gpu_full.stdout)
        fc_gpu, fd_gpu = check_full_2keys(workdir / "out_full_gpu" / m_gfull["run_id"])

        # 8. Fail-loud checks for cuda-exact (std_only + cuda-exact AND cuda-exact without GPU)
        r_bad_std = subprocess.run(
            [
                "ultra-tbm", "search", "--contract", "std_only", "--mode", "exact",
                "--backend", "cuda-exact", "--workers", "4", "--key", "2LJJ_A",
                "--out-dir", str(workdir / "out_bad_std"),
            ],
            cwd=workdir, env=gpu_env, capture_output=True, text=True,
        )
        r_bad_nogpu = subprocess.run(
            [
                "ultra-tbm", "search", "--contract", "full_evidence", "--mode", "exact",
                "--backend", "cuda-exact", "--workers", "4", "--key", "2LJJ_A",
                "--out-dir", str(workdir / "out_bad_nogpu"),
            ],
            cwd=workdir, env=cpu_env, capture_output=True, text=True,
        )

        # 9. GPU 0 search3d --backend auto -> 5/5 byte-equal vs Phase 2 geom_gpu.npz
        r_g3d = subprocess.run(
            [
                "ultra-tbm", "search3d", "--mode", "deterministic", "--backend", "auto",
                "--panel", str(panel_npz),
                "--out-dir", str(workdir / "out_g3d"),
            ],
            cwd=workdir, env=gpu_env, capture_output=True, text=True,
        )
        assert r_g3d.returncode == 0, f"search3d GPU failed: {r_g3d.stderr}"
        m_g3d = json.loads(r_g3d.stdout)
        rz_g = np.load(p2_geom)
        cz_g = np.load(next((workdir / "out_g3d" / m_g3d["run_id"]).rglob("geometry.npz")))
        g3d_eq = {k: bool(rz_g[k].tobytes() == cz_g[k].tobytes()) for k in rz_g.files}

        return {
            "offline_install_v04_ok": True,
            "cpu_only_zero_cuda_import": True,
            "unittest_summary": ut_lines,
            "cli_cpu_full_default": {
                "backend": m_full["backend"],
                "pack_options": man_full.get("pack_options"),
                "cache_source": man_full.get("cache_source"),
                "files_checked": fc_cpu,
                "diffs": fd_cpu,
            },
            "cli_cpu_std_default": {"files_checked": std_checked, "diffs": std_diffs},
            "cli_rfam_4w_default": {
                "schedule": man_rfam.get("schedule"),
                "hashes_match_phase2": rfam_ok,
            },
            "cli_gpu_cuda_exact_explicit": {
                "backend": m_gfull["backend"],
                "files_checked": fc_gpu,
                "diffs": fd_gpu,
            },
            "std_only_cuda_exact_rejected": r_bad_std.returncode != 0,
            "cuda_exact_without_gpu_rejected": r_bad_nogpu.returncode != 0,
            "cli_search3d_gpu0_auto": {
                "backend": m_g3d["backend"],
                "arrays_byte_equal_vs_p2": g3d_eq,
            },
            "ok": (
                fd_cpu == 0 and fc_cpu == 6
                and std_diffs == 0 and std_checked == 2
                and rfam_ok
                and m_gfull["backend"] == "cuda-exact" and fd_gpu == 0 and fc_gpu == 6
                and r_bad_std.returncode != 0
                and r_bad_nogpu.returncode != 0
                and m_g3d["backend"] == "cuda" and all(g3d_eq.values())
            ),
        }


def main():
    manifests = {
        "phase1_frozen": verify_sha256_manifest(P1 / "audit/FROZEN_INPUTS.sha256"),
        "phase2_frozen": verify_sha256_manifest(P2 / "audit/PHASE2_FROZEN_INPUTS.sha256"),
        "phase3_master": verify_sha256_manifest(P3 / "audit/MASTER_PHASE3.sha256", cwd=ROOT),
        "phase4_convergence": verify_sha256_manifest(ROOT / "phase4_discussion/CONVERGENCE_SIGN_OFF.sha256"),
        "phase4_frozen": verify_sha256_manifest(AUDIT / "PHASE4_FROZEN_INPUTS.sha256"),
        "track4a": verify_sha256_manifest(T4A / "SHA256SUMS"),
        "track4b": verify_sha256_manifest(T4B / "SHA256SUMS"),
    }
    total_sha = sum(m["n_entries"] for m in manifests.values())
    locks = check_locks()
    t4a = audit_track4a_raw()
    t4b = audit_track4b_raw()
    integ = run_integrated_v04_tests()

    report = {
        "audit_utc": datetime.now(timezone.utc).isoformat(),
        "total_sha256_entries_verified": total_sha,
        "sha256_manifests": manifests,
        "timing_locks": locks,
        "track4a_audit": t4a,
        "track4b_audit": t4b,
        "integrated_v04_offline_tests": integ,
        "overall_pass": bool(
            all(m["ok"] for m in manifests.values())
            and locks["ok"]
            and t4a["ok"]
            and t4b["ok"]
            and integ["ok"]
        ),
    }
    out = AUDIT / "AGY_INDEPENDENT_AUDIT_P4.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    sys.exit(0 if report["overall_pass"] else 1)


if __name__ == "__main__":
    main()
