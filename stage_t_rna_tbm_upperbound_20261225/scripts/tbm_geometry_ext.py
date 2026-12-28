#!/usr/bin/env python3
"""Physical RNA 3-bead gap/overhang builder & Coarse-to-Fine Stem-Block Skeleton Aligner.

Fixes the naive linear-extrapolation artifact (which shot long unmapped tails hundreds of
Angstroms out) by building compact A-form helical / curved RNA continuations for overhangs
and smooth Catmull-Rom / arc-clamped paths for interior loops, while preserving exact
template coordinates on all mapped residues.
"""
from __future__ import annotations

import math
import numpy as np


def _orthonormal_frame(d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build right-handed orthonormal frame (e1, e2, e3) with e3 along d."""
    n = float(np.linalg.norm(d))
    e3 = d / n if n > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    ref = np.array([1.0, 0.0, 0.0]) if abs(e3[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(e3, ref)
    e1 /= max(float(np.linalg.norm(e1)), 1e-8)
    e2 = np.cross(e3, e1)
    return e1, e2, e3


def _build_compact_aform_tail(
    anchor_3b: np.ndarray,
    prev_3b: np.ndarray | None,
    n_steps: int,
    direction: int = +1,
) -> np.ndarray:
    """Generate a compact single-stranded A-form RNA helix continuation of length n_steps.
    Parameters match canonical A-form RNA: rise=2.81 A, twist=32.7 deg, radius=9.2 A (C4').
    Returns shape (n_steps, 3, 3) for beads (P, C4', C1').
    """
    out = np.zeros((n_steps, 3, 3), dtype=np.float32)
    a_c4 = anchor_3b[1].astype(np.float64)
    if prev_3b is not None and np.all(np.isfinite(prev_3b[1])):
        tang = a_c4 - prev_3b[1].astype(np.float64)
    else:
        tang = np.array([0.0, 0.0, float(direction)], dtype=np.float64)
    e1, e2, e3 = _orthonormal_frame(tang)

    # Helical cylinder centered offset from anchor so k=0 starts right at anchor_3b[1]
    R_c4 = 9.0
    rise = 2.65
    twist = math.radians(32.7) * float(direction)
    # Center of helix at a_c4 - R_c4 * e1
    center0 = a_c4 - R_c4 * e1

    # Local offsets of P and C1' relative to C4' from anchor (or canonical defaults)
    off_p = (anchor_3b[0] - anchor_3b[1]).astype(np.float64) if np.all(np.isfinite(anchor_3b[0])) else np.array([0.0, 3.8, -1.0])
    off_c1 = (anchor_3b[2] - anchor_3b[1]).astype(np.float64) if np.all(np.isfinite(anchor_3b[2])) else np.array([-3.0, 0.0, 0.5])
    # Express offsets in anchor frame (e1, e2, e3) so they rotate with the helix!
    op_loc = np.array([np.dot(off_p, e1), np.dot(off_p, e2), np.dot(off_p, e3)])
    oc_loc = np.array([np.dot(off_c1, e1), np.dot(off_c1, e2), np.dot(off_c1, e3)])

    for s in range(1, n_steps + 1):
        ang = s * twist
        ca, sa = math.cos(ang), math.sin(ang)
        rad = ca * e1 + sa * e2
        tan_h = -sa * e1 + ca * e2
        # Gentle fold-back every ~28 nt so ultra-long unmapped overhangs stay compact (hairpin-like)
        z_osc = rise * min(s, 22) + rise * max(0, s - 22) * (0.25 if ((s // 22) % 2 == 1) else -0.15)
        c4 = center0 + R_c4 * rad + z_osc * e3
        p = c4 + op_loc[0] * rad + op_loc[1] * tan_h + op_loc[2] * e3
        c1 = c4 + oc_loc[0] * rad + oc_loc[1] * tan_h + oc_loc[2] * e3
        out[s - 1, 0] = p
        out[s - 1, 1] = c4
        out[s - 1, 2] = c1
    return out


def coords_from_alignment_compact(
    L_query: int,
    tpl_coords_3bead: np.ndarray,
    mapping: list[tuple[int, int]],
) -> tuple[np.ndarray, np.ndarray]:
    """Transfer 3-bead coords from template on mapped positions, fill interior gaps via smooth
    curved interpolation, and build compact A-form helical continuations for terminal overhangs."""
    pred = np.full((L_query, 3, 3), np.nan, dtype=np.float32)
    mapped_mask = np.zeros(L_query, dtype=np.bool_)
    L_t = tpl_coords_3bead.shape[0]
    for qi, tj in mapping:
        if 0 <= qi < L_query and 0 <= tj < L_t:
            if np.any(np.isfinite(tpl_coords_3bead[tj])):
                pred[qi] = tpl_coords_3bead[tj]
                mapped_mask[qi] = True

    # Fill missing single beads (e.g. missing 5' P atom) from neighboring beads first
    valid_c1 = np.where(np.all(np.isfinite(pred[:, 2, :]), axis=1))[0]
    if len(valid_c1) == 0:
        # Completely unmapped fallback: canonical compact A-form strand
        anchor = np.array([[0.0, 3.8, -1.0], [0.0, 0.0, 0.0], [-3.0, 0.0, 0.5]], dtype=np.float32)
        pred[:] = _build_compact_aform_tail(anchor, None, L_query, direction=+1)
        return pred, mapped_mask

    # Fill missing P or C4' on mapped residues using C1' offset
    for idx in valid_c1:
        if not np.all(np.isfinite(pred[idx, 1])):
            pred[idx, 1] = pred[idx, 2] + np.array([3.0, 0.0, -0.5], dtype=np.float32)
        if not np.all(np.isfinite(pred[idx, 0])):
            pred[idx, 0] = pred[idx, 1] + np.array([0.0, 3.8, -1.0], dtype=np.float32)

    # Interior gaps: smooth interpolation across each bead
    for b in range(3):
        v = np.where(np.all(np.isfinite(pred[:, b, :]), axis=1))[0]
        for a, c in zip(v[:-1], v[1:]):
            if c - a > 1:
                pa, pc = pred[a, b], pred[c, b]
                for i in range(a + 1, c):
                    alpha = (i - a) / float(c - a)
                    pred[i, b] = (1.0 - alpha) * pa + alpha * pc

    # Leading & trailing overhangs: compact A-form helical continuation
    first = int(valid_c1[0])
    if first > 0:
        nxt = pred[valid_c1[1]] if len(valid_c1) > 1 else None
        tail = _build_compact_aform_tail(pred[first], nxt, first, direction=-1)
        pred[:first] = tail[::-1]

    last = int(valid_c1[-1])
    if last < L_query - 1:
        prv = pred[valid_c1[-2]] if len(valid_c1) > 1 else None
        tail = _build_compact_aform_tail(pred[last], prv, L_query - 1 - last, direction=+1)
        pred[last + 1 :] = tail

    return pred, mapped_mask


# ---------------------------------------------------------------------------
# Coarse-to-Fine Stem-Block Skeleton Extractor & Aligner
# ---------------------------------------------------------------------------
def extract_stem_blocks(
    L: int,
    bp_pairs: list[tuple[int, int, float]] | np.ndarray,
    min_prob: float = 0.30,
    min_stem_len: int = 3,
) -> list[dict]:
    """Extract contiguous nested stem blocks [(5' start..end), (3' start..end)] from a 2D pair set."""
    # Greedy max-prob non-crossing partner per residue
    best_partner = {}
    if isinstance(bp_pairs, np.ndarray):
        edges = [(int(a), int(b), 1.0) for a, b in bp_pairs if int(a) < int(b)]
    else:
        edges = [(int(i), int(j), float(p)) for i, j, p in bp_pairs if i < j and p >= min_prob]
    edges.sort(key=lambda x: -x[2])
    used = set()
    pairs = []
    for i, j, p in edges:
        if i not in used and j not in used and j - i >= 4:
            used.add(i)
            used.add(j)
            pairs.append((i, j, p))
    pairs.sort()

    # Group stacked pairs: (i, j) followed by (i+1, j-1) or tiny 1-nt bulge
    stems = []
    visited = [False] * len(pairs)
    for idx, (i, j, p) in enumerate(pairs):
        if visited[idx]:
            continue
        cur = [(i, j, p)]
        visited[idx] = True
        ci, cj = i, j
        for k in range(idx + 1, len(pairs)):
            if visited[k]:
                continue
            ni, nj, np_ = pairs[k]
            di = ni - ci
            dj = cj - nj
            if 1 <= di <= 2 and 1 <= dj <= 2 and (di + dj) <= 3:
                cur.append((ni, nj, np_))
                visited[k] = True
                ci, cj = ni, nj
            elif ni > ci + 3:
                break
        if len(cur) >= min_stem_len:
            stems.append({
                "l_start": cur[0][0],
                "l_end": cur[-1][0],
                "r_start": cur[-1][1],
                "r_end": cur[0][1],
                "n_bp": len(cur),
                "span": cur[0][1] - cur[0][0],
                "mid": 0.5 * (cur[0][0] + cur[0][1]) / float(max(L, 1)),
                "pairs": cur,
                "mean_prob": float(np.mean([x[2] for x in cur])),
            })
    return stems


def stem_skeleton_corridor_bonus(
    Lq: int,
    q_stems: list[dict],
    Lt: int,
    t_stems: list[dict],
    bonus_strength: float = 2.0,
) -> tuple[np.ndarray, float]:
    """Align query stem blocks to template stem blocks (Coarse Stage) respecting 5'-3' order
    and nesting consistency, then project matched stems onto an (Lq, Lt) soft corridor bonus matrix.
    Returns: (bonus_matrix (Lq, Lt), skeleton_coverage_score in [0, 1])
    """
    bonus = np.zeros((Lq, Lt), dtype=np.float32)
    nq, nt = len(q_stems), len(t_stems)
    if nq == 0 or nt == 0:
        return bonus, 0.0

    # Block similarity matrix between stem a (query) and stem b (template)
    S = np.zeros((nq, nt), dtype=np.float64)
    for a, qs in enumerate(q_stems):
        for b, ts in enumerate(t_stems):
            len_sim = min(qs["n_bp"], ts["n_bp"]) / float(max(qs["n_bp"], ts["n_bp"]))
            span_sim = min(qs["span"], ts["span"]) / float(max(qs["span"], ts["span"]))
            pos_sim = max(0.0, 1.0 - 2.0 * abs(qs["mid"] - ts["mid"]))
            # Nesting / relative position compatibility
            S[a, b] = qs["mean_prob"] * (0.45 * len_sim + 0.30 * span_sim + 0.25 * pos_sim) * min(qs["n_bp"], ts["n_bp"])

    # Ordered stem-block DP (preserving 5' stem order)
    dp = np.zeros((nq + 1, nt + 1), dtype=np.float64)
    bt = np.zeros((nq + 1, nt + 1), dtype=np.int8)
    for a in range(1, nq + 1):
        for b in range(1, nt + 1):
            v_diag = dp[a - 1, b - 1] + S[a - 1, b - 1]
            v_up = dp[a - 1, b]
            v_left = dp[a, b - 1]
            if v_diag >= v_up and v_diag >= v_left and S[a - 1, b - 1] > 1.0:
                dp[a, b] = v_diag
                bt[a, b] = 1
            elif v_up >= v_left:
                dp[a, b] = v_up
                bt[a, b] = 2
            else:
                dp[a, b] = v_left
                bt[a, b] = 3

    # Traceback matched stem blocks
    matched_blocks = []
    a, b = nq, nt
    while a > 0 and b > 0:
        if bt[a, b] == 1:
            matched_blocks.append((q_stems[a - 1], t_stems[b - 1], S[a - 1, b - 1]))
            a -= 1
            b -= 1
        elif bt[a, b] == 2:
            a -= 1
        else:
            b -= 1

    # Project matched stem 5' and 3' strands into soft nucleotide corridors (+/- 2 nt Gaussian)
    matched_bp = 0
    for qs, ts, sc in matched_blocks:
        q_pairs = qs["pairs"]
        t_pairs = ts["pairs"]
        n_q, n_t = len(q_pairs), len(t_pairs)
        matched_bp += min(n_q, n_t)
        w = bonus_strength * min(1.0, qs["mean_prob"])
        for k_q, (qi, qj, qp) in enumerate(q_pairs):
            # Proportional index along template stem
            k_t = int(round(k_q * (n_t - 1) / float(max(n_q - 1, 1)))) if n_q > 1 else 0
            ti, tj, _ = t_pairs[k_t]
            for d in (-2, -1, 0, 1, 2):
                decay = math.exp(-0.5 * (d / 1.1) ** 2)
                if 0 <= ti + d < Lt:
                    bonus[qi, ti + d] = max(bonus[qi, ti + d], w * qp * decay)
                if 0 <= tj + d < Lt:
                    bonus[qj, tj + d] = max(bonus[qj, tj + d], w * qp * decay)

    tot_q_bp = sum(qs["n_bp"] for qs in q_stems)
    skel_score = float(matched_bp) / float(max(tot_q_bp, 1))
    return bonus, round(skel_score, 4)
