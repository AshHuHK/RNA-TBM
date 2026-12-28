#!/usr/bin/env python3
"""Unified, bug-free evaluation & 3D coordinate geometry utilities for Stage T RNA TBM."""
from __future__ import annotations

import numpy as np


def rna_tm_d0(L: int) -> float:
    """US-align / RNA-align standard RNA d0(L)."""
    if L >= 30:
        return max(0.7, 0.6 * ((L - 0.5) ** 0.5) - 2.5)
    if L >= 24:
        return 0.7
    if L >= 20:
        return 0.6
    if L >= 16:
        return 0.5
    if L >= 12:
        return 0.4
    return 0.3


def kabsch_fit(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Find proper rotation R (det=+1) and translation t minimizing ||(P @ R + t) - Q||_F."""
    P = np.asarray(P, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    if len(P) < 3:
        return np.eye(3), np.zeros(3), float("nan")
    cP = P.mean(axis=0)
    cQ = Q.mean(axis=0)
    P0 = P - cP
    Q0 = Q - cQ
    H = P0.T @ Q0
    U, _, Vt = np.linalg.svd(H)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1.0
        R = U @ Vt
    t = cQ - cP @ R
    diff = (P @ R + t) - Q
    rmsd = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))
    return R, t, rmsd


def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    return kabsch_fit(P, Q)[2]


def tm_score_fixed_correspondence(P: np.ndarray, Q: np.ndarray, L_norm: int | None = None) -> float:
    """Iterative TM-score maximization for a fixed 1-to-1 correspondence P[k] <-> Q[k]."""
    P = np.asarray(P, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    n = len(P)
    if n < 3:
        return 0.0
    if L_norm is None:
        L_norm = n
    d0 = rna_tm_d0(L_norm)
    d0_sq = d0 * d0
    d0_search = max(d0, 4.5)

    best_tm = 0.0
    # Seed windows: full, half, quarter, plus local 8-nt fragments
    win_sizes = sorted({n, max(4, n // 2), max(4, n // 4), min(n, 8)}, reverse=True)
    for w in win_sizes:
        step = max(1, w // 2)
        starts = list(range(0, max(1, n - w + 1), step))
        if n - w not in starts and n - w >= 0:
            starts.append(n - w)
        for s in starts:
            subP = P[s : s + w]
            subQ = Q[s : s + w]
            R, t, _ = kabsch_fit(subP, subQ)
            for _ in range(4):
                P_aln = P @ R + t
                d2 = np.sum((P_aln - Q) ** 2, axis=1)
                tm = float(np.sum(1.0 / (1.0 + d2 / d0_sq)) / float(L_norm))
                if tm > best_tm:
                    best_tm = tm
                mask = d2 <= (d0_search * d0_search)
                if mask.sum() < 3:
                    idx = np.argsort(d2)[: max(3, min(n, 6))]
                    R_new, t_new, _ = kabsch_fit(P[idx], Q[idx])
                else:
                    R_new, t_new, _ = kabsch_fit(P[mask], Q[mask])
                if np.allclose(R, R_new, atol=1e-4) and np.allclose(t, t_new, atol=1e-3):
                    break
                R, t = R_new, t_new
    return best_tm


def lddt_c1(pred_c1: np.ndarray, gt_c1: np.ndarray, cutoff: float = 15.0) -> float:
    """Superposition-free C1'-C1' lDDT over resolved residue pairs |i-j| >= 2."""
    valid = np.all(np.isfinite(pred_c1), axis=1) & np.all(np.isfinite(gt_c1), axis=1)
    idx = np.where(valid)[0]
    if len(idx) < 4:
        return 0.0
    P = pred_c1[idx].astype(np.float64)
    G = gt_c1[idx].astype(np.float64)
    dG = np.sqrt(np.sum((G[:, None, :] - G[None, :, :]) ** 2, axis=-1))
    dP = np.sqrt(np.sum((P[:, None, :] - P[None, :, :]) ** 2, axis=-1))
    sep = np.abs(idx[:, None] - idx[None, :])
    mask = (sep >= 2) & (dG < cutoff)
    if not np.any(mask):
        return 0.0
    err = np.abs(dP[mask] - dG[mask])
    score = 0.25 * (
        np.mean(err < 0.5) + np.mean(err < 1.0) + np.mean(err < 2.0) + np.mean(err < 4.0)
    )
    return float(score)


def coords_from_alignment(
    L_query: int,
    tpl_coords_3bead: np.ndarray,
    mapping: list[tuple[int, int]],
) -> tuple[np.ndarray, np.ndarray]:
    """Transfer 3-bead (P, C4', C1') coordinates from template via mapping [(qi, tj), ...]
    and fill unmapped gaps smoothly (linear interpolation inside, clamped extension at termini).

    Returns:
        pred_3bead: (L_query, 3, 3) float32
        mapped_mask: (L_query,) bool
    """
    pred = np.full((L_query, 3, 3), np.nan, dtype=np.float32)
    mapped_mask = np.zeros(L_query, dtype=np.bool_)
    L_t = tpl_coords_3bead.shape[0]
    for qi, tj in mapping:
        if 0 <= qi < L_query and 0 <= tj < L_t:
            if np.any(np.isfinite(tpl_coords_3bead[tj])):
                pred[qi] = tpl_coords_3bead[tj]
                mapped_mask[qi] = True

    # Per-bead smooth gap filling
    for b in range(3):
        valid_idx = np.where(np.all(np.isfinite(pred[:, b, :]), axis=1))[0]
        if len(valid_idx) == 0:
            continue
        if len(valid_idx) == 1:
            k0 = valid_idx[0]
            for i in range(L_query):
                if i != k0:
                    pred[i, b] = pred[k0, b] + np.array([5.8 * (i - k0), 0.0, 0.0], dtype=np.float32)
            continue
        # Interior linear interpolation
        for a, c in zip(valid_idx[:-1], valid_idx[1:]):
            if c - a > 1:
                pa, pc = pred[a, b], pred[c, b]
                for i in range(a + 1, c):
                    alpha = (i - a) / float(c - a)
                    pred[i, b] = (1.0 - alpha) * pa + alpha * pc
        # Leading overhang
        first = valid_idx[0]
        if first > 0:
            nxt = valid_idx[1]
            step = (pred[first, b] - pred[nxt, b]) / float(nxt - first)
            nrm = float(np.linalg.norm(step))
            if nrm > 1e-4:
                step = step * (min(nrm, 5.9) / nrm)
            else:
                step = np.array([5.5, 0.0, 0.0], dtype=np.float32)
            for i in range(first - 1, -1, -1):
                pred[i, b] = pred[first, b] + step * float(first - i)
        # Trailing overhang
        last = valid_idx[-1]
        if last < L_query - 1:
            prv = valid_idx[-2]
            step = (pred[last, b] - pred[prv, b]) / float(last - prv)
            nrm = float(np.linalg.norm(step))
            if nrm > 1e-4:
                step = step * (min(nrm, 5.9) / nrm)
            else:
                step = np.array([5.5, 0.0, 0.0], dtype=np.float32)
            for i in range(last + 1, L_query):
                pred[i, b] = pred[last, b] + step * float(i - last)

    return pred, mapped_mask


def evaluate_prediction_against_query(
    pred_3bead: np.ndarray,
    val_entry: dict,
    mapped_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Evaluate predicted (L, 3, 3) against all homomer chains of val_entry (Bug #3 fix: min RMSD chain)."""
    L = val_entry["length"]
    chains = val_entry.get("all_chains") or [{"chain_id": val_entry["chain_id"], "coords_3bead": val_entry["coords_3bead"]}]

    best_res = None
    for ch in chains:
        gt = ch["coords_3bead"]
        # 3-bead RMSD over all finite (r, b) in BOTH pred and gt
        p_flat = pred_3bead.reshape(-1, 3)
        g_flat = gt.reshape(-1, 3)
        ok = np.all(np.isfinite(p_flat), axis=1) & np.all(np.isfinite(g_flat), axis=1)
        if ok.sum() < 3:
            continue
        rmsd_3b = kabsch_rmsd(p_flat[ok], g_flat[ok])

        # C1'-only RMSD & TM-score & lDDT
        ok_c1 = np.all(np.isfinite(pred_3bead[:, 2, :]), axis=1) & np.all(np.isfinite(gt[:, 2, :]), axis=1)
        n_gt_c1 = int(np.sum(np.all(np.isfinite(gt[:, 2, :]), axis=1)))
        if ok_c1.sum() >= 3:
            rmsd_c1 = kabsch_rmsd(pred_3bead[ok_c1, 2, :], gt[ok_c1, 2, :])
            tm_c1 = tm_score_fixed_correspondence(pred_3bead[ok_c1, 2, :], gt[ok_c1, 2, :], L_norm=max(n_gt_c1, 1))
            lddt = lddt_c1(pred_3bead[:, 2, :], gt[:, 2, :])
        else:
            rmsd_c1, tm_c1, lddt = float("nan"), 0.0, 0.0

        rmsd_mapped = float("nan")
        if mapped_mask is not None:
            mm = np.repeat(mapped_mask, 3) & ok
            if mm.sum() >= 3:
                rmsd_mapped = kabsch_rmsd(p_flat[mm], g_flat[mm])

        res = {
            "chain_id": ch["chain_id"],
            "rmsd_3bead": round(rmsd_3b, 4),
            "rmsd_c1": round(rmsd_c1, 4),
            "rmsd_mapped_3bead": round(rmsd_mapped, 4) if np.isfinite(rmsd_mapped) else None,
            "tm_c1": round(tm_c1, 4),
            "lddt_c1": round(lddt, 4),
            "n_atoms_eval": int(ok.sum()),
            "n_c1_eval": int(ok_c1.sum()),
            "coverage": round(float(mapped_mask.mean()), 4) if mapped_mask is not None else 1.0,
        }
        if best_res is None or res["rmsd_3bead"] < best_res["rmsd_3bead"]:
            best_res = res

    return best_res or {
        "chain_id": "",
        "rmsd_3bead": float("nan"),
        "rmsd_c1": float("nan"),
        "rmsd_mapped_3bead": None,
        "tm_c1": 0.0,
        "lddt_c1": 0.0,
        "n_atoms_eval": 0,
        "n_c1_eval": 0,
        "coverage": 0.0,
    }
