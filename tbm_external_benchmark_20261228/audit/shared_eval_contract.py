#!/usr/bin/env python3
"""Frozen shared evaluation, reconstruction, and timing-lock contract for POST22_47 RNA-TBM benchmark.

Both Track A (Codex #1) and Track B (Codex #2) import this read-only module to guarantee:
1. Identical strict monotonic alignment validation.
2. Identical >=3 direct C1' anchor hit rule (preventing 0-anchor synthetic A-form false hits).
3. Identical unified 3-bead coordinate reconstruction via coords_from_alignment_compact.
4. Uniform prediction bundle schema for AGY independent scoring against sealed GT.
5. Disjoint exclusive TIMING_LOCK logging with zero UTC overlap.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import resource
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

BASE = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
U_SCRIPTS = BASE / "work_tbm_upperbound_20261225/scripts"
if str(U_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(U_SCRIPTS))

import tbm_geometry_ext as G  # noqa: E402

BENCH_ROOT = BASE / "work_tbm_benchmark_20261228"
TIMING_LOCK_PATH = BENCH_ROOT / "audit/TIMING_LOCK"

MIN_DIRECT_C1_ANCHORS = 3


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_template_legal(
    query_date: str,
    query_pdb: str,
    query_len: int,
    tpl_date: str,
    tpl_pdb: str,
    tpl_len: int,
    tpl_c1_cov: float,
    max_cutoff_date: str = "2021-09-30",
) -> tuple[bool, str]:
    """Strict per-query template legality check (rejects empty dates, same-date, future, same-PDB, out-of-band)."""
    if not tpl_date or not isinstance(tpl_date, str):
        return False, "empty_date"
    if not query_date or not isinstance(query_date, str):
        return False, "empty_query_date"
    if tpl_date > max_cutoff_date:
        return False, "after_cutoff"
    if tpl_date >= query_date:
        return False, "not_strictly_prior"
    if not tpl_pdb or tpl_pdb == query_pdb:
        return False, "same_pdb"
    if tpl_c1_cov < 0.5:
        return False, "low_c1_cov"
    if tpl_len * 2 < query_len or tpl_len > 2 * query_len:
        return False, "length_out_of_band"
    return True, "ok"


def validate_mapping(L_query: int, L_tpl: int, mapping: list[tuple[int, int]] | list[list[int]]) -> list[tuple[int, int]]:
    """Verify strictly monotonic 1-to-1 in-bounds alignment mapping [(qi, tj), ...]."""
    if L_query <= 0 or L_tpl <= 0:
        raise ValueError(f"Invalid lengths L_query={L_query}, L_tpl={L_tpl}")
    out: list[tuple[int, int]] = []
    prev_q = -1
    prev_t = -1
    for pair in mapping:
        if len(pair) != 2:
            raise ValueError(f"Bad mapping pair: {pair}")
        qi, tj = int(pair[0]), int(pair[1])
        if not (0 <= qi < L_query):
            raise ValueError(f"Query index out of bounds: {qi} not in [0, {L_query})")
        if not (0 <= tj < L_tpl):
            raise ValueError(f"Template index out of bounds: {tj} not in [0, {L_tpl})")
        if qi <= prev_q or tj <= prev_t:
            raise ValueError(f"Non-monotonic or duplicate mapping: ({prev_q},{prev_t}) -> ({qi},{tj})")
        out.append((qi, tj))
        prev_q, prev_t = qi, tj
    return out


def reconstruct_3bead_unified(
    L_query: int,
    tpl_coords_3bead: np.ndarray,
    mapping: list[tuple[int, int]] | list[list[int]],
    min_direct_c1: int = MIN_DIRECT_C1_ANCHORS,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Unified 3-bead coordinate builder with explicit pre-fill anchor & coverage accounting.

    CRITICAL: Fixes the 0-anchor trap of coords_from_alignment_compact by requiring
    n_direct_c1 >= min_direct_c1 (default 3) BEFORE invoking compact A-form filling.
    If valid_hit is False, returns (None, stats) so empty/degenerate hits are NEVER
    scored as synthetic A-form templates.
    """
    tpl = np.asarray(tpl_coords_3bead, dtype=np.float32)
    if tpl.ndim != 3 or tpl.shape[1:] != (3, 3):
        raise ValueError(f"Expected template shape (L_t, 3, 3), got {tpl.shape}")
    L_tpl = int(tpl.shape[0])
    clean_map = validate_mapping(L_query, L_tpl, mapping)

    direct_any = np.zeros(L_query, dtype=np.bool_)
    direct_c1 = np.zeros(L_query, dtype=np.bool_)
    direct_3b = np.zeros(L_query, dtype=np.bool_)
    for qi, tj in clean_map:
        row = tpl[tj]
        if np.any(np.isfinite(row)):
            direct_any[qi] = True
        if np.all(np.isfinite(row[2])):
            direct_c1[qi] = True
        if np.all(np.isfinite(row)):
            direct_3b[qi] = True

    n_aligned = len(clean_map)
    n_direct_any = int(direct_any.sum())
    n_direct_c1 = int(direct_c1.sum())
    n_direct_3b = int(direct_3b.sum())

    if n_aligned == 0:
        fail_reason = "empty_mapping"
    elif n_direct_c1 == 0:
        fail_reason = "no_direct_c1"
    elif n_direct_c1 < min_direct_c1:
        fail_reason = "lt3_direct_c1"
    else:
        fail_reason = None

    stats: dict[str, Any] = {
        "n_aligned": n_aligned,
        "aligned_cov": round(n_aligned / float(L_query), 6),
        "n_direct_any": n_direct_any,
        "direct_any_cov": round(n_direct_any / float(L_query), 6),
        "n_direct_c1": n_direct_c1,
        "direct_c1_cov": round(n_direct_c1 / float(L_query), 6),
        "n_direct_3bead": n_direct_3b,
        "direct_3bead_cov": round(n_direct_3b / float(L_query), 6),
        "valid_hit": fail_reason is None,
        "fail_reason": fail_reason,
    }
    if fail_reason is not None:
        stats["n_interp_c1"] = 0
        stats["n_tail_c1"] = 0
        stats["pred_sha256"] = None
        return None, stats

    c1_pos = np.flatnonzero(direct_c1)
    first_c1, last_c1 = int(c1_pos[0]), int(c1_pos[-1])
    n_tail = first_c1 + (L_query - 1 - last_c1)
    n_interp = (last_c1 - first_c1 + 1) - n_direct_c1

    pred, mapped_mask = G.coords_from_alignment_compact(L_query, tpl, clean_map)
    pred = np.ascontiguousarray(pred, dtype=np.float32)
    if pred.shape != (L_query, 3, 3) or not np.all(np.isfinite(pred)):
        raise ValueError(f"Reconstructed 3-bead coordinates are non-finite or wrong shape: {pred.shape}")

    stats["n_interp_c1"] = int(n_interp)
    stats["n_tail_c1"] = int(n_tail)
    stats["mapped_mask_count"] = int(mapped_mask.sum())
    stats["pred_sha256"] = sha256_bytes(pred.tobytes())
    return pred, stats


def validate_native_c1(L_query: int, pred_c1: np.ndarray) -> tuple[np.ndarray, str]:
    """Validate single-point native C1' coordinate array (L_query, 3) float32 — NEVER duplicated to 3-bead."""
    arr = np.ascontiguousarray(pred_c1, dtype=np.float32)
    if arr.shape != (L_query, 3) or not np.all(np.isfinite(arr)):
        raise ValueError(f"Invalid native C1' array: shape={arr.shape}, expected ({L_query}, 3) finite")
    return arr, sha256_bytes(arr.tobytes())


def write_method_bundle(
    out_dir: Path,
    *,
    method_id: str,
    tier: str,
    description: str,
    view: str,  # "unified_3bead" | "native_c1" | "direct_3d"
    pool_sha256: str,
    query_records: list[dict[str, Any]],
    coords_by_tid: dict[str, dict[str, np.ndarray]],
    extra_meta: dict[str, Any] | None = None,
) -> Path:
    """Write a standardized, SHA-256 verifiable prediction bundle for AGY independent scoring.

    Each entry in `query_records` MUST contain:
      tid, q_idx, length, legal_rows_sha256, n_legal, n_scored, n_hits,
      slots: list of up to 4 (or 5 for native) slot dicts:
        {slot_idx, valid_hit, fail_reason, is_fallback, is_synthetic_fill,
         tpl_row_id, tpl_tid, tpl_pdb_id, score, mapping (list of [qi,tj] or None),
         n_aligned, n_direct_c1, direct_c1_cov, direct_3bead_cov, pred_sha256, coord_key}
    `coords_by_tid[tid]` maps `coord_key` (e.g. "slot0", "slot0_mask") -> ndarray.
    """
    out_dir = Path(out_dir)
    cdir = out_dir / "coords"
    cdir.mkdir(parents=True, exist_ok=True)

    coord_hashes = {}
    for tid, arrays in sorted(coords_by_tid.items()):
        p = cdir / f"{tid}.npz"
        np.savez(p, **arrays)
        coord_hashes[f"coords/{tid}.npz"] = sha256_file(p)

    pred_path = out_dir / "predictions.jsonl"
    with pred_path.open("w") as f:
        for rec in query_records:
            f.write(json.dumps(rec, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")

    manifest = {
        "schema": "TBMBenchmarkBundleV1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "method_id": method_id,
        "tier": tier,
        "description": description,
        "view": view,
        "pool_sha256": pool_sha256,
        "n_queries": len(query_records),
        "predictions_jsonl_sha256": sha256_file(pred_path),
        "coord_files": coord_hashes,
        "extra_meta": extra_meta or {},
    }
    mpath = out_dir / "bundle_manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")
    return mpath


@contextmanager
def timing_lock(
    log_jsonl: Path,
    *,
    track: str,
    stage: str,
    gpu_visible: str = "",
    note: str = "",
):
    """Exclusive flock on audit/TIMING_LOCK with mandatory JSONL audit logging.

    Hold in parent process until ALL child processes have exited.
    """
    TIMING_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    log_jsonl.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(TIMING_LOCK_PATH), os.O_CREAT | os.O_RDWR, 0o666)
    fcntl.flock(fd, fcntl.LOCK_EX)
    start_utc = datetime.now(timezone.utc).isoformat()
    t0 = time.monotonic()
    exc_info = None
    try:
        yield
    except BaseException as exc:
        exc_info = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        t1 = time.monotonic()
        end_utc = datetime.now(timezone.utc).isoformat()
        try:
            aff = sorted(os.sched_getaffinity(0))
        except Exception:
            aff = []
        peak_rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        child_rss_kib = int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
        rec = {
            "track": track,
            "stage": stage,
            "start": start_utc,
            "end": end_utc,
            "duration_s": round(t1 - t0, 4),
            "pid": os.getpid(),
            "cpu_affinity": aff,
            "gpu_visible": gpu_visible,
            "peak_rss_kib": peak_rss_kib,
            "child_peak_rss_kib": child_rss_kib,
            "ok": exc_info is None,
            "error": exc_info,
            "note": note,
        }
        with log_jsonl.open("a") as f:
            f.write(json.dumps(rec, sort_keys=True, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
