#!/usr/bin/env python3
"""Track T0-AGY: Fast 1D Baseline Parity + RNAfold BPP + First-Wave Pure-Algorithmic
2D Pairwise-Geometry Prior (Q_ik x T_jl) + Iterative Pair-Support DP + 3D Structural Consensus Reranker.

All outputs stay strictly inside:
  work_tbm_upperbound_20261225/track_T0_agy_baselines/
"""
from __future__ import annotations

import json
import math
import os
import pickle
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_tbm_upperbound_20261225")
CORPUS_DIR = ROOT / "shared_corpus"
OUT_DIR = ROOT / "track_T0_agy_baselines"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RNAFOLD_BIN = "/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/vienna/bin/RNAfold"

sys.path.insert(0, str(ROOT / "scripts"))
import tbm_metrics as TM


# ---------------------------------------------------------------------------
# 1. Fast RNAfold -p partition-function BPP extractor (all 39 val queries)
# ---------------------------------------------------------------------------
def run_rnafold_one(args: tuple[str, str]) -> tuple[str, dict]:
    qid, seq = args
    clean_seq = re.sub(r"[^ACGU]", "N", seq.upper().replace("T", "U"))
    L = len(clean_seq)
    with tempfile.TemporaryDirectory() as td:
        cmd = [RNAFOLD_BIN, "-p", "--noPS"]
        # Actually we need dp.ps to read exact BPP! So omit --noPS (or use -p)
        cmd = [RNAFOLD_BIN, "-p"]
        p = subprocess.run(
            cmd, input=f">{qid}\n{clean_seq}\n", text=True,
            capture_output=True, cwd=td, check=False, timeout=180,
        )
        mfe_ss = "." * L
        lines = [ln.strip() for ln in p.stdout.splitlines() if ln.strip()]
        for ln in lines:
            if len(ln) >= L and set(ln[:L]).issubset({".", "(", ")"}):
                mfe_ss = ln[:L]
                break
        dp_ps = Path(td) / f"{qid}_dp.ps"
        bpp_edges = []
        if dp_ps.exists():
            for ln in dp_ps.read_text().splitlines():
                if ln.endswith(" ubox"):
                    parts = ln.split()
                    if len(parts) >= 4:
                        try:
                            i = int(parts[0]) - 1
                            j = int(parts[1]) - 1
                            prob = float(parts[2]) ** 2
                            if 0 <= i < j < L and prob >= 0.05:
                                bpp_edges.append((i, j, round(prob, 4)))
                        except ValueError:
                            pass
    paired_prob = np.zeros(L, dtype=np.float32)
    for i, j, pr in bpp_edges:
        paired_prob[i] += pr
        paired_prob[j] += pr
    paired_prob = np.clip(paired_prob, 0.0, 1.0)
    return qid, {
        "mfe_ss": mfe_ss,
        "bpp_edges": bpp_edges,       # list of (i, j, p) with p >= 0.05
        "paired_prob": paired_prob,   # (L,) float32
    }


# ---------------------------------------------------------------------------
# 2. Fast C-speed-like vectorized NW & Iterative Pair-Support DP
# ---------------------------------------------------------------------------
def nw_global_align(
    seq_q: str,
    seq_t: str,
    match: float = 2.0,
    mismatch: float = -1.0,
    gap_open: float = -3.0,
    gap_ext: float = -0.5,
    extra_score: np.ndarray | None = None,
    band: int | None = None,
) -> tuple[float, list[tuple[int, int]], float, float]:
    """Affine-gap Needleman-Wunsch (with optional per-cell bonus matrix & adaptive band).
    Returns: (score, mapping [(qi, tj)], global_ident, coverage)
    """
    Lq, Lt = len(seq_q), len(seq_t)
    # Use linear gap when long to stay super fast in pure Python/NumPy, or banded affine
    NEG = -1e9
    if band is None:
        # Adaptive band: at least |Lq - Lt| + 36, or full if Lq*Lt <= 160000
        if Lq * Lt <= 160000:
            bw = max(Lq, Lt)
        else:
            bw = abs(Lq - Lt) + max(48, int(0.22 * max(Lq, Lt)))
    else:
        bw = max(band, abs(Lq - Lt) + 12)

    q_arr = np.frombuffer(seq_q.encode("ascii"), dtype=np.uint8)
    t_arr = np.frombuffer(seq_t.encode("ascii"), dtype=np.uint8)

    # Precompute match matrix (Lq, Lt)
    S = np.where(q_arr[:, None] == t_arr[None, :], match, mismatch).astype(np.float32)
    if extra_score is not None:
        S += extra_score

    # Fast banded DP in Python over rows using vectorized row? Actually inner j loop for banded is fast,
    # OR use Bio.Align.PairwiseAligner (C speed!) when extra_score is None!
    if extra_score is None:
        from Bio.Align import PairwiseAligner
        aligner = PairwiseAligner()
        aligner.mode = "global"
        aligner.match_score = match
        aligner.mismatch_score = mismatch
        aligner.open_gap_score = gap_open
        aligner.extend_gap_score = gap_ext
        aln = aligner.align(seq_q, seq_t)[0]
        score = float(aln.score)
        mapping = []
        matches = 0
        for (qs, qe), (ts, te) in zip(aln.aligned[0], aln.aligned[1]):
            for k in range(qe - qs):
                qi, tj = int(qs + k), int(ts + k)
                mapping.append((qi, tj))
                if seq_q[qi] == seq_t[tj]:
                    matches += 1
        ident = matches / float(max(Lq, 1))
        cov = len(mapping) / float(max(Lq, 1))
        return score, mapping, ident, cov

    # General matrix-scored DP (linear gap = -2.2, fast enough for top-K <= 50)
    gap = -2.2
    dp = np.full((Lq + 1, Lt + 1), NEG, dtype=np.float32)
    bt = np.zeros((Lq + 1, Lt + 1), dtype=np.uint8)  # 1: diag, 2: up (q gap), 3: left (t gap)
    dp[0, 0] = 0.0
    for i in range(1, min(Lq, bw) + 1):
        dp[i, 0] = gap * i
        bt[i, 0] = 2
    for j in range(1, min(Lt, bw) + 1):
        dp[0, j] = gap * j
        bt[0, j] = 3

    ratio = Lt / float(max(Lq, 1))
    S_list = S.tolist()
    dp_list = dp.tolist()
    bt_list = bt.tolist()
    for i in range(1, Lq + 1):
        center = int(round(i * ratio))
        j_lo = max(1, center - bw)
        j_hi = min(Lt, center + bw)
        row_s = S_list[i - 1]
        prev_row = dp_list[i - 1]
        cur_row = dp_list[i]
        cur_bt = bt_list[i]
        for j in range(j_lo, j_hi + 1):
            v_diag = prev_row[j - 1] + row_s[j - 1]
            v_up = prev_row[j] + gap
            v_left = cur_row[j - 1] + gap
            if v_diag >= v_up and v_diag >= v_left:
                cur_row[j] = v_diag
                cur_bt[j] = 1
            elif v_up >= v_left:
                cur_row[j] = v_up
                cur_bt[j] = 2
            else:
                cur_row[j] = v_left
                cur_bt[j] = 3

    # Traceback
    i, j = Lq, Lt
    mapping = []
    matches = 0
    while i > 0 or j > 0:
        b = bt_list[i][j]
        if b == 1:
            qi, tj = i - 1, j - 1
            mapping.append((qi, tj))
            if seq_q[qi] == seq_t[tj]:
                matches += 1
            i -= 1
            j -= 1
        elif b == 2:
            i -= 1
        elif b == 3:
            j -= 1
        else:
            if i > 0:
                i -= 1
            else:
                j -= 1
    mapping.reverse()
    ident = matches / float(max(Lq, 1))
    cov = len(mapping) / float(max(Lq, 1))
    return float(dp_list[Lq][Lt]), mapping, ident, cov


# ---------------------------------------------------------------------------
# 3. 2D Pairwise-Geometry Prior Score (Q_ik x T_jl) & Iterative Pair-Support DP
# ---------------------------------------------------------------------------
def compute_pair_geometry_score(
    q_bpp_edges: list[tuple[int, int, float]],
    q_paired_prob: np.ndarray,
    tpl_entry: dict,
    mapping: list[tuple[int, int]],
) -> dict[str, float]:
    """Evaluate how well query's predicted 2D pairing graph Q_ik aligns onto template's
    REAL 3D structure (C1'-C1' distance in [8.0, 13.0] A + native 3D base-pair graph T_jl)."""
    q2t = {qi: tj for qi, tj in mapping}
    c1 = tpl_entry["coords_3bead"][:, 2, :]
    tpl_cww = set()
    for a, b in tpl_entry["bp_cww"]:
        tpl_cww.add((int(a), int(b)))
        tpl_cww.add((int(b), int(a)))
    tpl_nc = set()
    for a, b in tpl_entry["bp_nc"]:
        tpl_nc.add((int(a), int(b)))
        tpl_nc.add((int(b), int(a)))
    tpl_paired = tpl_entry["paired_mask"]

    total_w = 0.0
    geom_sat_w = 0.0     # Smooth Gaussian satisfaction around C1'-C1' = 10.6 A (sigma=2.0 A)
    bp_exact_w = 0.0     # Exact native template 3D base-pair match
    severe_viol_w = 0.0  # Paired query bases landing > 18 A apart in template 3D!

    for qi, qk, pr in q_bpp_edges:
        if pr < 0.10:
            continue
        total_w += pr
        if qi not in q2t or qk not in q2t:
            continue
        tj, tl = q2t[qi], q2t[qk]
        if tj == tl:
            continue
        p1, p2 = c1[tj], c1[tl]
        if not (np.all(np.isfinite(p1)) and np.all(np.isfinite(p2))):
            continue
        d = float(np.linalg.norm(p1 - p2))
        # Smooth physical satisfaction: optimal cWW C1'-C1' distance is ~10.6 A
        g_sat = math.exp(-0.5 * ((d - 10.6) / 2.2) ** 2)
        geom_sat_w += pr * g_sat
        if (tj, tl) in tpl_cww:
            bp_exact_w += pr
        elif (tj, tl) in tpl_nc:
            bp_exact_w += 0.5 * pr
        if d > 18.0:
            severe_viol_w += pr * min(1.0, (d - 18.0) / 15.0)

    # Also 1D paired-state compatibility
    p1d_agree = 0.0
    if mapping:
        qs = np.array([qi for qi, _ in mapping], dtype=np.int32)
        ts = np.array([tj for _, tj in mapping], dtype=np.int32)
        qp = q_paired_prob[qs]
        tp = tpl_paired[ts].astype(np.float32)
        p1d_agree = float(1.0 - np.mean(np.abs(qp - tp)))

    denom = max(total_w, 1e-6)
    return {
        "q_bpp_weight": round(total_w, 3),
        "pair_geom_sat": round(geom_sat_w / denom, 4) if total_w > 0.5 else p1d_agree,
        "pair_bp_exact": round(bp_exact_w / denom, 4) if total_w > 0.5 else 0.0,
        "pair_severe_viol": round(severe_viol_w / denom, 4) if total_w > 0.5 else 0.0,
        "paired_1d_agree": round(p1d_agree, 4),
    }


def iterative_pair_support_realign(
    q_seq: str,
    q_bpp_edges: list[tuple[int, int, float]],
    q_paired_prob: np.ndarray,
    tpl_entry: dict,
    init_mapping: list[tuple[int, int]],
    n_iters: int = 2,
    lam_pair: float = 1.6,
    lam_1d: float = 0.6,
) -> list[tuple[int, int]]:
    """2-round iterative Pair-Support DP:
    s'(i, j) = s_seq(i, j) + lam_1d * (1 - 2|p_q(i) - p_t(j)|) + lam_pair * pair_support(i, j)
    where pair_support(i, j) rewards placing i->j if i's query partners k map onto template
    partners l that are physically paired (or within 8.5-12.5 A C1'-C1') with j!
    """
    Lq = len(q_seq)
    Lt = tpl_entry["length"]
    if Lq * Lt > 250000 or len(q_bpp_edges) < 3:
        return init_mapping

    # Build sparse query partner lists
    q_partners: list[list[tuple[int, float]]] = [[] for _ in range(Lq)]
    for i, k, pr in q_bpp_edges:
        if pr >= 0.15:
            q_partners[i].append((k, pr))
            q_partners[k].append((i, pr))

    # Build template 3D base-pair partner lists (cWW + non-canonical)
    t_partners: list[list[tuple[int, float]]] = [[] for _ in range(Lt)]
    for a, b in tpl_entry["bp_cww"]:
        a, b = int(a), int(b)
        t_partners[a].append((b, 1.0))
        t_partners[b].append((a, 1.0))
    for a, b in tpl_entry["bp_nc"]:
        a, b = int(a), int(b)
        t_partners[a].append((b, 0.5))
        t_partners[b].append((a, 0.5))

    # Static 1D paired-state compatibility bonus
    tp = tpl_entry["paired_mask"].astype(np.float32)
    bonus_1d = lam_1d * (1.0 - 2.0 * np.abs(q_paired_prob[:, None] - tp[None, :])).astype(np.float32)

    cur_map = init_mapping
    for _ in range(n_iters):
        q2t = np.full(Lq, -1, dtype=np.int32)
        for qi, tj in cur_map:
            q2t[qi] = tj
        pair_bonus = np.zeros((Lq, Lt), dtype=np.float32)
        # For every query pair (i, k) with prob pr, if k is currently mapped to l = q2t[k],
        # add bonus to (i, j) for every template partner j of l (plus +/-1 soft corridor)!
        for i in range(Lq):
            if not q_partners[i]:
                continue
            for k, pr in q_partners[i]:
                tl = int(q2t[k])
                if tl < 0:
                    continue
                for tj, tw in t_partners[tl]:
                    w = lam_pair * pr * tw
                    pair_bonus[i, tj] += w
                    if tj > 0:
                        pair_bonus[i, tj - 1] += 0.25 * w
                    if tj + 1 < Lt:
                        pair_bonus[i, tj + 1] += 0.25 * w

        extra = bonus_1d + np.clip(pair_bonus, 0.0, 4.0)
        bw = abs(Lq - Lt) + max(28, int(0.18 * max(Lq, Lt)))
        _, new_map, _, _ = nw_global_align(q_seq, tpl_entry["seq"], extra_score=extra, band=bw)
        if new_map == cur_map:
            break
        cur_map = new_map
    return cur_map


# ---------------------------------------------------------------------------
# 4. Fast K-mer prefilter + Full 1D / Pair-Geometry / 3D-Consensus Evaluation
# ---------------------------------------------------------------------------
_KMER_LUT = {"A": 0, "C": 1, "G": 2, "U": 3}


def seq_kmer_set(seq: str, k: int = 5) -> set[int]:
    out = set()
    mask = (1 << (2 * k)) - 1
    code = 0
    run = 0
    for ch in seq:
        v = _KMER_LUT.get(ch, -1)
        if v < 0:
            code = 0
            run = 0
        else:
            code = ((code << 2) | v) & mask
            run += 1
            if run >= k:
                out.add(code)
    return out


# Global read-only references for multiprocessing workers
G_TRAINS = None
G_TRAIN_KMERS = None
G_TRAIN_TID_MAP = None


def init_worker(trains):
    global G_TRAINS, G_TRAIN_KMERS, G_TRAIN_TID_MAP
    G_TRAINS = trains
    G_TRAIN_KMERS = [seq_kmer_set(t["seq"], k=5) for t in trains]
    G_TRAIN_TID_MAP = {t["tid"]: idx for idx, t in enumerate(trains)}


def process_one_query(args: tuple[dict, dict]) -> dict:
    val_e, ss_info = args
    qid = val_e["tid"]
    qseq = val_e["seq"]
    Lq = val_e["length"]
    v961 = val_e["v961_ref"]

    # 1. Exact v9.6.1 rank-1 template metric parity check
    v961_idx = G_TRAIN_TID_MAP[v961["v961_tpl"]]
    v961_tpl = G_TRAINS[v961_idx]
    _, m_ref, id_ref, cov_ref = nw_global_align(qseq, v961_tpl["seq"])
    pred_ref, mm_ref = TM.coords_from_alignment(Lq, v961_tpl["coords_3bead"], m_ref)
    ev_ref = TM.evaluate_prediction_against_query(pred_ref, val_e, mm_ref)

    # 2. Fast 1D k-mer + length filter across all 7,925 train templates -> Top 180
    qk = seq_kmer_set(qseq, k=5)
    scored = []
    for idx, t in enumerate(G_TRAINS):
        Lt = t["length"]
        lr = min(Lq, Lt) / float(max(Lq, Lt))
        if lr < 0.45:
            continue
        tk = G_TRAIN_KMERS[idx]
        inter = len(qk & tk)
        jacc = inter / float(max(len(qk | tk), 1))
        scored.append((jacc * (0.5 + 0.5 * lr), idx))
    scored.sort(reverse=True)
    cand_indices = [idx for _, idx in scored[:180]]
    if v961_idx not in cand_indices:
        cand_indices.append(v961_idx)

    # 3. Exact NW alignment on top-180 -> take Top-96 by 1D NW score
    hits = []
    for idx in cand_indices:
        t = G_TRAINS[idx]
        sc, mapping, ident, cov = nw_global_align(qseq, t["seq"])
        nw_norm = sc / float(max(Lq, 1))
        hits.append({
            "idx": idx,
            "tid": t["tid"],
            "pdb_id": t["pdb_id"],
            "length": t["length"],
            "nw_score": round(sc, 3),
            "nw_norm": round(nw_norm, 4),
            "ident": round(ident, 4),
            "cov": round(cov, 4),
            "mapping_1d": mapping,
        })
    hits.sort(key=lambda h: (h["nw_norm"], h["ident"]), reverse=True)
    top96 = hits[:96]

    # 4. Evaluate 1D hits + 2D Pairwise-Geometry score on Top-96
    q_edges = ss_info["bpp_edges"]
    q_pp = ss_info["paired_prob"]

    for h in top96:
        t = G_TRAINS[h["idx"]]
        pred_1d, mm_1d = TM.coords_from_alignment(Lq, t["coords_3bead"], h["mapping_1d"])
        ev_1d = TM.evaluate_prediction_against_query(pred_1d, val_e, mm_1d)
        pg = compute_pair_geometry_score(q_edges, q_pp, t, h["mapping_1d"])
        h["eval_1d"] = ev_1d
        h["pair_geom"] = pg
        h["pred_1d_c1"] = pred_1d[:, 2, :]  # keep for 3D structural consensus
        # Combined zero-shot Pair-Geometry Rerank score (no GT used!)
        h["score_1d_only"] = h["nw_norm"]
        h["score_2d_pair_rerank"] = (
            0.55 * h["ident"]
            + 0.15 * h["cov"]
            + 0.35 * pg["pair_geom_sat"]
            + 0.20 * pg["pair_bp_exact"]
            + 0.10 * pg["paired_1d_agree"]
            - 0.35 * pg["pair_severe_viol"]
        )

    # 5. Multi-Template 3D Structural Consensus (among Top-24 by 2D Pair Rerank, deduplicating identical PDBs)
    top_for_cons = sorted(top96, key=lambda h: h["score_2d_pair_rerank"], reverse=True)[:24]
    # Pairwise C1' TM-score matrix among Top-24 (zero GT!)
    n_c = len(top_for_cons)
    cons_tm = np.zeros(n_c, dtype=np.float64)
    for a in range(n_c):
        Pa = top_for_cons[a]["pred_1d_c1"]
        w_sum, tm_sum = 0.0, 0.0
        for b in range(n_c):
            if a == b:
                continue
            # Downweight identical PDB or exact same sequence so consensus requires independent templates
            w = 0.25 if top_for_cons[a]["pdb_id"] == top_for_cons[b]["pdb_id"] else 1.0
            Pb = top_for_cons[b]["pred_1d_c1"]
            ok = np.all(np.isfinite(Pa), axis=1) & np.all(np.isfinite(Pb), axis=1)
            if ok.sum() >= 6:
                tm_ab = TM.tm_score_fixed_correspondence(Pa[ok], Pb[ok], L_norm=Lq)
                tm_sum += w * tm_ab
                w_sum += w
        cons_tm[a] = tm_sum / max(w_sum, 1e-6)
        top_for_cons[a]["consensus_tm"] = round(float(cons_tm[a]), 4)
        top_for_cons[a]["score_2d_plus_consensus"] = round(
            top_for_cons[a]["score_2d_pair_rerank"] + 0.30 * float(cons_tm[a]), 5
        )

    # 6. Iterative Pair-Support DP Realignment on Top-12 candidates (by 2D+Consensus)
    top_realign = sorted(top_for_cons, key=lambda h: h["score_2d_plus_consensus"], reverse=True)[:12]
    for h in top_realign:
        t = G_TRAINS[h["idx"]]
        m_pair = iterative_pair_support_realign(qseq, q_edges, q_pp, t, h["mapping_1d"], n_iters=2)
        pred_p, mm_p = TM.coords_from_alignment(Lq, t["coords_3bead"], m_pair)
        ev_p = TM.evaluate_prediction_against_query(pred_p, val_e, mm_p)
        pg_p = compute_pair_geometry_score(q_edges, q_pp, t, m_pair)
        h["eval_pair_dp"] = ev_p
        h["pair_geom_after_dp"] = pg_p
        # Accept pair-DP alignment ONLY if it strictly improves or preserves blind 2D pair_geom_sat without dropping cov > 0.10
        cov_p = float(mm_p.mean())
        accept = (pg_p["pair_geom_sat"] >= h["pair_geom"]["pair_geom_sat"] + 0.01) and (cov_p >= h["cov"] - 0.10)
        h["pair_dp_accepted"] = bool(accept)
        h["eval_gated_pair_dp"] = ev_p if accept else h["eval_1d"]

    # Summarize methods for this query
    by_1d = top96  # already sorted by score_1d_only
    by_2d = sorted(top96, key=lambda h: h["score_2d_pair_rerank"], reverse=True)
    by_cons = sorted(top_for_cons, key=lambda h: h["score_2d_plus_consensus"], reverse=True)

    # Strip heavy arrays before returning
    top96_light = []
    for h in top96:
        top96_light.append({
            "tid": h["tid"], "ident": h["ident"], "cov": h["cov"], "nw_norm": h["nw_norm"],
            "score_2d_pair_rerank": round(h["score_2d_pair_rerank"], 5),
            "consensus_tm": h.get("consensus_tm"),
            "score_2d_plus_consensus": h.get("score_2d_plus_consensus"),
            "rmsd_1d": h["eval_1d"]["rmsd_3bead"],
            "tm_1d": h["eval_1d"]["tm_c1"],
            "lddt_1d": h["eval_1d"]["lddt_c1"],
            "pair_geom": h["pair_geom"],
        })

    return {
        "qid": qid,
        "length": Lq,
        "v961_ref_rmsd": v961["v961_rmsd"],
        "v961_tpl": v961["v961_tpl"],
        "parity_nw_on_v961_tpl": ev_ref,
        "A0_1d_rank1": {"tid": by_1d[0]["tid"], **by_1d[0]["eval_1d"], "ident": by_1d[0]["ident"]},
        "A0_1d_best4": min((h["eval_1d"] for h in by_1d[:4]), key=lambda e: e["rmsd_3bead"]),
        "A0_1d_oracle96": min(
            ({"tid": h["tid"], **h["eval_1d"], "ident": h["ident"]} for h in by_1d),
            key=lambda e: e["rmsd_3bead"],
        ),
        "A1_2d_pair_rank1": {"tid": by_2d[0]["tid"], **by_2d[0]["eval_1d"], "ident": by_2d[0]["ident"], "pair_geom": by_2d[0]["pair_geom"]},
        "A1_2d_pair_best4": min((h["eval_1d"] for h in by_2d[:4]), key=lambda e: e["rmsd_3bead"]),
        "A2_2d_cons_rank1": {"tid": by_cons[0]["tid"], **by_cons[0]["eval_1d"], "ident": by_cons[0]["ident"], "cons_tm": by_cons[0]["consensus_tm"]},
        "A2_2d_cons_best4": min((h["eval_1d"] for h in by_cons[:4]), key=lambda e: e["rmsd_3bead"]),
        "A3_2d_cons_pairdp_rank1": {"tid": by_cons[0]["tid"], **by_cons[0]["eval_gated_pair_dp"], "accepted": by_cons[0]["pair_dp_accepted"]},
        "A3_2d_cons_pairdp_best4": min((h["eval_gated_pair_dp"] for h in by_cons[:4]), key=lambda e: e["rmsd_3bead"]),
        "top96_pool": top96_light,
    }


def main():
    t0 = time.time()
    print("Loading shared corpus...")
    with open(CORPUS_DIR / "train_templates.pkl", "rb") as f:
        trains = pickle.load(f)
    with open(CORPUS_DIR / "val_queries_39.pkl", "rb") as f:
        vals = pickle.load(f)

    print(f"Running RNAfold -p on {len(vals)} val queries...")
    with ProcessPoolExecutor(max_workers=16) as ex:
        ss_list = list(ex.map(run_rnafold_one, [(v["tid"], v["seq"]) for v in vals]))
    ss_map = dict(ss_list)
    with open(OUT_DIR / "val39_rnafold_bpp.pkl", "wb") as f:
        pickle.dump(ss_map, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"RNAfold done in {time.time()-t0:.1f}s.")

    print(f"Evaluating 1D baseline + 2D Pair-Geometry Rerank + 3D Consensus + Iterative Pair-Support DP across {len(trains)} templates...")
    t1 = time.time()
    with ProcessPoolExecutor(max_workers=24, initializer=init_worker, initargs=(trains,)) as ex:
        results = list(ex.map(process_one_query, [(v, ss_map[v["tid"]]) for v in vals]))
    print(f"All 39 queries finished in {time.time()-t1:.1f}s (total {time.time()-t0:.1f}s).")

    # Aggregate summary
    def agg(key, field="rmsd_3bead"):
        arr = [r[key][field] for r in results if r[key][field] is not None and np.isfinite(r[key][field])]
        return {
            "mean": round(float(np.mean(arr)), 4),
            "median": round(float(np.median(arr)), 4),
            "n": len(arr),
            "mean_no_9xcf2": round(float(np.mean([r[key][field] for r in results if r["qid"] != "9xcf_2"])), 4),
        }

    v961_rmsds = [r["v961_ref_rmsd"] for r in results]
    summary = {
        "n_queries": len(results),
        "n_train_templates": len(trains),
        "elapsed_sec": round(time.time() - t0, 2),
        "v961_PlanB_neff_ref": {
            "rank1_mean": round(float(np.mean(v961_rmsds)), 4),
            "rank1_median": round(float(np.median(v961_rmsds)), 4),
            "best4_mean_from_audit": 13.37,
            "best4_cm_from_audit": 13.27,
        },
        "parity_nw_on_v961_tpl": {
            "rmsd_3bead": agg("parity_nw_on_v961_tpl", "rmsd_3bead"),
            "tm_c1": agg("parity_nw_on_v961_tpl", "tm_c1"),
            "lddt_c1": agg("parity_nw_on_v961_tpl", "lddt_c1"),
        },
        "A0_1d_rank1": {"rmsd_3bead": agg("A0_1d_rank1", "rmsd_3bead"), "tm_c1": agg("A0_1d_rank1", "tm_c1"), "lddt_c1": agg("A0_1d_rank1", "lddt_c1")},
        "A0_1d_best4": {"rmsd_3bead": agg("A0_1d_best4", "rmsd_3bead"), "tm_c1": agg("A0_1d_best4", "tm_c1")},
        "A0_1d_oracle96": {"rmsd_3bead": agg("A0_1d_oracle96", "rmsd_3bead"), "tm_c1": agg("A0_1d_oracle96", "tm_c1")},
        "A1_2d_pair_rank1": {"rmsd_3bead": agg("A1_2d_pair_rank1", "rmsd_3bead"), "tm_c1": agg("A1_2d_pair_rank1", "tm_c1"), "lddt_c1": agg("A1_2d_pair_rank1", "lddt_c1")},
        "A1_2d_pair_best4": {"rmsd_3bead": agg("A1_2d_pair_best4", "rmsd_3bead"), "tm_c1": agg("A1_2d_pair_best4", "tm_c1")},
        "A2_2d_cons_rank1": {"rmsd_3bead": agg("A2_2d_cons_rank1", "rmsd_3bead"), "tm_c1": agg("A2_2d_cons_rank1", "tm_c1"), "lddt_c1": agg("A2_2d_cons_rank1", "lddt_c1")},
        "A2_2d_cons_best4": {"rmsd_3bead": agg("A2_2d_cons_best4", "rmsd_3bead"), "tm_c1": agg("A2_2d_cons_best4", "tm_c1")},
        "A3_2d_cons_pairdp_rank1": {"rmsd_3bead": agg("A3_2d_cons_pairdp_rank1", "rmsd_3bead"), "tm_c1": agg("A3_2d_cons_pairdp_rank1", "tm_c1"), "lddt_c1": agg("A3_2d_cons_pairdp_rank1", "lddt_c1")},
        "A3_2d_cons_pairdp_best4": {"rmsd_3bead": agg("A3_2d_cons_pairdp_best4", "rmsd_3bead"), "tm_c1": agg("A3_2d_cons_pairdp_best4", "tm_c1")},
    }

    with open(OUT_DIR / "t0_agy_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    with open(OUT_DIR / "t0_agy_results_39.json", "w") as f:
        json.dump(results, f, indent=2)

    # Save compact TSV
    lines = ["qid\tlen\tv961_r1\tparity_v961\tA0_1d_r1\tA1_2d_r1\tA2_cons_r1\tA3_pdp_r1\tA2_best4\tA0_ora96\tA0_tm\tA2_tm\tA3_tm"]
    for r in results:
        lines.append("\t".join([
            r["qid"], str(r["length"]),
            f"{r['v961_ref_rmsd']:.2f}",
            f"{r['parity_nw_on_v961_tpl']['rmsd_3bead']:.2f}",
            f"{r['A0_1d_rank1']['rmsd_3bead']:.2f}",
            f"{r['A1_2d_pair_rank1']['rmsd_3bead']:.2f}",
            f"{r['A2_2d_cons_rank1']['rmsd_3bead']:.2f}",
            f"{r['A3_2d_cons_pairdp_rank1']['rmsd_3bead']:.2f}",
            f"{r['A2_2d_cons_best4']['rmsd_3bead']:.2f}",
            f"{r['A0_1d_oracle96']['rmsd_3bead']:.2f}",
            f"{r['A0_1d_rank1']['tm_c1']:.3f}",
            f"{r['A2_2d_cons_rank1']['tm_c1']:.3f}",
            f"{r['A3_2d_cons_pairdp_rank1']['tm_c1']:.3f}",
        ]))
    (OUT_DIR / "t0_agy_per_query.tsv").write_text("\n".join(lines) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
