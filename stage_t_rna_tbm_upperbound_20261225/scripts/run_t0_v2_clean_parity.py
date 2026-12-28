#!/usr/bin/env python3
"""Track T0-AGY v2: Clean v9.6.1 Parity (-8.0/-0.4 affine NW) + Compact A-Form Overhangs +
Coarse-to-Fine Stem-Block Skeleton Alignment + 2D Pairwise-Geometry Prior + 3D Structural Consensus.

Reports BOTH exact v9.6.1-parity Mapped 3-bead RMSD AND Full-Query Compact 3-bead RMSD + TM-score + lDDT!
"""
from __future__ import annotations

import json
import math
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from Bio.Align import PairwiseAligner

ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_tbm_upperbound_20261225")
CORPUS_DIR = ROOT / "shared_corpus"
OUT_DIR = ROOT / "track_T0_agy_baselines"

sys.path.insert(0, str(ROOT / "scripts"))
import tbm_metrics as TM
import tbm_geometry_ext as GEXT
from run_t0_agy_prototype import compute_pair_geometry_score, seq_kmer_set, nw_global_align


def nw_v961_exact(seq_q: str, seq_t: str) -> tuple[float, list[tuple[int, int]], float, float]:
    """Exact Biopython affine NW parameters from Obsidian Vault (tbm_v6_search.py:34-37):
    match=+2.0, mismatch=-1.5, open_gap=-8.0, extend_gap=-0.4 (including edge gaps)."""
    Lq = len(seq_q)
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.5
    aligner.open_gap_score = -8.0
    aligner.extend_gap_score = -0.4
    aln = aligner.align(seq_q, seq_t)[0]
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
    return float(aln.score), mapping, ident, cov


def coarse_to_fine_pair_realign(
    q_seq: str,
    q_bpp_edges: list[tuple[int, int, float]],
    q_paired_prob: np.ndarray,
    q_stems: list[dict],
    tpl_entry: dict,
    t_stems: list[dict],
    init_mapping: list[tuple[int, int]],
    lam_skel: float = 1.6,
    lam_pair: float = 1.4,
    lam_1d: float = 0.5,
) -> tuple[list[tuple[int, int]], float]:
    """Two-stage Coarse-to-Fine alignment:
    Stage 1: Align stem-block skeletons -> soft corridor bonus matrix.
    Stage 2: 2-round Iterative Pair-Support DP combining sequence + 1D SS + skeleton corridor + 2D pair support.
    """
    Lq = len(q_seq)
    Lt = tpl_entry["length"]
    if Lq * Lt > 280000:
        return init_mapping, 0.0

    skel_bonus, skel_cov = GEXT.stem_skeleton_corridor_bonus(Lq, q_stems, Lt, t_stems, bonus_strength=lam_skel)

    q_partners: list[list[tuple[int, float]]] = [[] for _ in range(Lq)]
    for i, k, pr in q_bpp_edges:
        if pr >= 0.15:
            q_partners[i].append((k, pr))
            q_partners[k].append((i, pr))

    t_partners: list[list[tuple[int, float]]] = [[] for _ in range(Lt)]
    for a, b in tpl_entry["bp_cww"]:
        a, b = int(a), int(b)
        t_partners[a].append((b, 1.0))
        t_partners[b].append((a, 1.0))
    for a, b in tpl_entry["bp_nc"]:
        a, b = int(a), int(b)
        t_partners[a].append((b, 0.5))
        t_partners[b].append((a, 0.5))

    tp = tpl_entry["paired_mask"].astype(np.float32)
    bonus_1d = lam_1d * (1.0 - 2.0 * np.abs(q_paired_prob[:, None] - tp[None, :])).astype(np.float32)

    cur_map = init_mapping
    for _ in range(2):
        q2t = np.full(Lq, -1, dtype=np.int32)
        for qi, tj in cur_map:
            q2t[qi] = tj
        pair_bonus = np.zeros((Lq, Lt), dtype=np.float32)
        for i in range(Lq):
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

        extra = bonus_1d + skel_bonus + np.clip(pair_bonus, 0.0, 3.5)
        # Adaptive wide band so stem-loop indels > 18 nt are NEVER clipped!
        bw = abs(Lq - Lt) + max(36, int(0.25 * max(Lq, Lt)))
        _, new_map, _, _ = nw_global_align(
            q_seq, tpl_entry["seq"], match=2.0, mismatch=-1.5, extra_score=extra, band=bw
        )
        if new_map == cur_map:
            break
        cur_map = new_map
    return cur_map, skel_cov


G_TRAINS = None
G_KMERS = None
G_TID_MAP = None
G_TSTEMS = None


def init_worker(trains):
    global G_TRAINS, G_KMERS, G_TID_MAP, G_TSTEMS
    G_TRAINS = trains
    G_KMERS = [seq_kmer_set(t["seq"], k=5) for t in trains]
    G_TID_MAP = {t["tid"]: i for i, t in enumerate(trains)}
    G_TSTEMS = [GEXT.extract_stem_blocks(t["length"], t["bp_cww"], min_stem_len=3) for t in trains]


def eval_compact(Lq: int, tpl: dict, mapping: list[tuple[int, int]], val_e: dict):
    pred, mm = GEXT.coords_from_alignment_compact(Lq, tpl["coords_3bead"], mapping)
    ev = TM.evaluate_prediction_against_query(pred, val_e, mm)
    return pred, mm, ev


def process_one(args):
    val_e, ss_info = args
    qid = val_e["tid"]
    qseq = val_e["seq"]
    Lq = val_e["length"]
    v961 = val_e["v961_ref"]
    q_edges = ss_info["bpp_edges"]
    q_pp = ss_info["paired_prob"]
    q_stems = GEXT.extract_stem_blocks(Lq, q_edges, min_prob=0.30, min_stem_len=3)

    # 1. Exact v9.6.1 rank-1 template parity check with exact v9.6.1 NW gap penalties
    v961_idx = G_TID_MAP[v961["v961_tpl"]]
    v961_tpl = G_TRAINS[v961_idx]
    _, m_ref, id_ref, cov_ref = nw_v961_exact(qseq, v961_tpl["seq"])
    _, _, ev_ref = eval_compact(Lq, v961_tpl, m_ref, val_e)

    # 2. Fast 1D k-mer + length filter -> Top-180
    qk = seq_kmer_set(qseq, k=5)
    scored = []
    for idx, t in enumerate(G_TRAINS):
        Lt = t["length"]
        lr = min(Lq, Lt) / float(max(Lq, Lt))
        if lr < 0.50:
            continue
        tk = G_KMERS[idx]
        jacc = len(qk & tk) / float(max(len(qk | tk), 1))
        scored.append((jacc * (0.45 + 0.55 * lr), idx))
    scored.sort(reverse=True)
    cand_indices = [idx for _, idx in scored[:180]]
    if v961_idx not in cand_indices:
        cand_indices.append(v961_idx)

    # 3. Exact v9.6.1 NW on Top-180 -> Top-96
    hits = []
    for idx in cand_indices:
        t = G_TRAINS[idx]
        sc, mapping, ident, cov = nw_v961_exact(qseq, t["seq"])
        nw_norm = sc / float(max(2.0 * Lq, 1.0))
        hits.append({
            "idx": idx, "tid": t["tid"], "pdb_id": t["pdb_id"], "length": t["length"],
            "nw_norm": round(nw_norm, 4), "ident": round(ident, 4), "cov": round(cov, 4),
            "mapping_1d": mapping,
        })
    # Rank by balanced 1D sequence + coverage score
    hits.sort(key=lambda h: (0.50 * h["nw_norm"] + 0.35 * h["ident"] + 0.15 * h["cov"]), reverse=True)
    top96 = hits[:96]

    # 4. Evaluate 1D + 2D Pair-Geometry + Stem Skeleton Compatibility on Top-96
    for h in top96:
        t = G_TRAINS[h["idx"]]
        pred, mm, ev = eval_compact(Lq, t, h["mapping_1d"], val_e)
        pg = compute_pair_geometry_score(q_edges, q_pp, t, h["mapping_1d"])
        _, skel_cov = GEXT.stem_skeleton_corridor_bonus(Lq, q_stems, t["length"], G_TSTEMS[h["idx"]])
        h["eval_1d"] = ev
        h["pair_geom"] = pg
        h["skel_cov"] = skel_cov
        h["pred_c1"] = pred[:, 2, :]
        # Coverage-protected 2D Pair-Geometry + Skeleton score (prevents short fragmented hits!)
        cov_pen = max(0.0, 0.72 - h["cov"]) * 1.2
        h["score_2d_skel"] = (
            0.40 * h["ident"]
            + 0.25 * h["nw_norm"]
            + 0.20 * h["cov"]
            + 0.30 * pg["pair_geom_sat"]
            + 0.18 * pg["pair_bp_exact"]
            + 0.12 * skel_cov
            + 0.10 * pg["paired_1d_agree"]
            - 0.30 * pg["pair_severe_viol"]
            - cov_pen
        )

    # 5. Multi-Template 3D Structural Consensus on Top-24 by score_2d_skel
    top24 = sorted(top96, key=lambda h: h["score_2d_skel"], reverse=True)[:24]
    n_c = len(top24)
    for a in range(n_c):
        Pa = top24[a]["pred_c1"]
        w_sum, tm_sum = 0.0, 0.0
        for b in range(n_c):
            if a == b:
                continue
            w = 0.20 if top24[a]["pdb_id"] == top24[b]["pdb_id"] else 1.0
            Pb = top24[b]["pred_c1"]
            ok = np.all(np.isfinite(Pa), axis=1) & np.all(np.isfinite(Pb), axis=1)
            if ok.sum() >= 6:
                tm_sum += w * TM.tm_score_fixed_correspondence(Pa[ok], Pb[ok], L_norm=Lq)
                w_sum += w
        ctm = tm_sum / max(w_sum, 1e-6)
        top24[a]["cons_tm"] = round(float(ctm), 4)
        top24[a]["score_2d_skel_cons"] = round(top24[a]["score_2d_skel"] + 0.28 * float(ctm), 5)

    # 6. Coarse-to-Fine Stem-Skeleton + Iterative Pair-Support DP Realignment on Top-10
    top_c2f = sorted(top24, key=lambda h: h["score_2d_skel_cons"], reverse=True)[:10]
    for h in top_c2f:
        t = G_TRAINS[h["idx"]]
        m_c2f, _ = coarse_to_fine_pair_realign(
            qseq, q_edges, q_pp, q_stems, t, G_TSTEMS[h["idx"]], h["mapping_1d"]
        )
        _, mm_c2f, ev_c2f = eval_compact(Lq, t, m_c2f, val_e)
        pg_c2f = compute_pair_geometry_score(q_edges, q_pp, t, m_c2f)
        # Strict blind acceptance gate: accept C2F alignment only when pair_geom_sat improves AND coverage preserved
        accept = (
            pg_c2f["pair_geom_sat"] >= h["pair_geom"]["pair_geom_sat"] + 0.015
            and pg_c2f["pair_severe_viol"] <= h["pair_geom"]["pair_severe_viol"] + 0.02
            and float(mm_c2f.mean()) >= h["cov"] - 0.08
        )
        h["c2f_accepted"] = bool(accept)
        h["eval_c2f"] = ev_c2f if accept else h["eval_1d"]

    by_1d = top96
    by_2d = sorted(top96, key=lambda h: h["score_2d_skel"], reverse=True)
    by_cons = sorted(top24, key=lambda h: h["score_2d_skel_cons"], reverse=True)

    return {
        "qid": qid,
        "length": Lq,
        "v961_ref_rmsd": v961["v961_rmsd"],
        "parity_v961_nw": ev_ref,
        "B0_1d_r1": {"tid": by_1d[0]["tid"], **by_1d[0]["eval_1d"]},
        "B0_1d_best4": min((h["eval_1d"] for h in by_1d[:4]), key=lambda e: e["rmsd_3bead"]),
        "B0_1d_ora96": min((h["eval_1d"] for h in by_1d), key=lambda e: e["rmsd_3bead"]),
        "B1_2d_skel_r1": {"tid": by_2d[0]["tid"], **by_2d[0]["eval_1d"]},
        "B1_2d_skel_best4": min((h["eval_1d"] for h in by_2d[:4]), key=lambda e: e["rmsd_3bead"]),
        "B2_cons_r1": {"tid": by_cons[0]["tid"], **by_cons[0]["eval_1d"]},
        "B2_cons_best4": min((h["eval_1d"] for h in by_cons[:4]), key=lambda e: e["rmsd_3bead"]),
        "B3_c2f_r1": {"tid": by_cons[0]["tid"], **by_cons[0]["eval_c2f"], "accepted": by_cons[0]["c2f_accepted"]},
        "B3_c2f_best4": min((h["eval_c2f"] for h in by_cons[:4]), key=lambda e: e["rmsd_3bead"]),
    }


def main():
    t0 = time.time()
    with open(CORPUS_DIR / "train_templates.pkl", "rb") as f:
        trains = pickle.load(f)
    with open(CORPUS_DIR / "val_queries_39.pkl", "rb") as f:
        vals = pickle.load(f)
    with open(OUT_DIR / "val39_rnafold_bpp.pkl", "rb") as f:
        ss_map = pickle.load(f)

    with ProcessPoolExecutor(max_workers=24, initializer=init_worker, initargs=(trains,)) as ex:
        results = list(ex.map(process_one, [(v, ss_map[v["tid"]]) for v in vals]))

    def agg(key, field):
        arr = [r[key][field] for r in results if r[key].get(field) is not None and np.isfinite(r[key][field])]
        return {"mean": round(float(np.mean(arr)), 4), "median": round(float(np.median(arr)), 4)}

    summary = {
        "elapsed_sec": round(time.time() - t0, 2),
        "v961_ref_rank1_mapped_mean": round(float(np.mean([r["v961_ref_rmsd"] for r in results])), 4),
        "v961_ref_rank1_mapped_median": round(float(np.median([r["v961_ref_rmsd"] for r in results])), 4),
        "v961_ref_best4_mean": 13.37,
    }
    for k in ["parity_v961_nw", "B0_1d_r1", "B0_1d_best4", "B0_1d_ora96", "B1_2d_skel_r1", "B1_2d_skel_best4", "B2_cons_r1", "B2_cons_best4", "B3_c2f_r1", "B3_c2f_best4"]:
        summary[k] = {
            "full_rmsd_3b": agg(k, "rmsd_3bead"),
            "mapped_rmsd_3b": agg(k, "rmsd_mapped_3bead"),
            "tm_c1": agg(k, "tm_c1"),
            "lddt_c1": agg(k, "lddt_c1"),
            "cov": agg(k, "coverage"),
        }

    with open(OUT_DIR / "t0_v2_clean_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    with open(OUT_DIR / "t0_v2_clean_results_39.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
