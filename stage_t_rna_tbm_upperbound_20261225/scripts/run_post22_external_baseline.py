#!/usr/bin/env python3
"""Zero-shot external generalization test on untouched POST22_47 (2022-2024 PDBs)
using ONLY strictly <=2021-09-30 train templates (4,966 entities, 0 PDB overlap).

Applies the EXACT FROZEN pure-algorithmic T0 v2 weights (zero tuning on POST22_47!):
  - B0_1d: exact v9.6.1 affine NW (+2.0 / -1.5 / -8.0 / -0.4)
  - B1_2d_skel: + 2D Pair-Geometry (Q_ik x T_jl) + Stem-Skeleton Rerank
  - B3_c2f: + 3D Structural Consensus Medoid + Coarse-to-Fine Stem-Skeleton + 2-Round Pair-Support DP
Compares head-to-head against Protenix v0.5.0 (v05_B0) and Protenix-v2 (v2_c10) on POST22_47!
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_tbm_upperbound_20261225")
OUT_DIR = ROOT / "track_T_agy_post22_and_analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "scripts"))
import tbm_metrics as TM
import tbm_geometry_ext as GEXT
from run_t0_agy_prototype import run_rnafold_one, compute_pair_geometry_score, seq_kmer_set
from run_t0_v2_clean_parity import nw_v961_exact, coarse_to_fine_pair_realign, eval_compact

G_TRAINS = None
G_KMERS = None
G_TSTEMS = None


def init_worker(trains):
    global G_TRAINS, G_KMERS, G_TSTEMS
    G_TRAINS = trains
    G_KMERS = [seq_kmer_set(t["seq"], k=5) for t in trains]
    G_TSTEMS = [GEXT.extract_stem_blocks(t["length"], t["bp_cww"], min_stem_len=3) for t in trains]


def process_one_post22(args):
    q_e, ss_info = args
    qid = q_e["tid"]
    qseq = q_e["seq"]
    Lq = q_e["length"]
    q_edges = ss_info["bpp_edges"]
    q_pp = ss_info["paired_prob"]
    q_stems = GEXT.extract_stem_blocks(Lq, q_edges, min_prob=0.30, min_stem_len=3)

    # Fast 1D k-mer + length filter across 4,966 <=2021-09-30 templates -> Top-180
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

    # Exact v9.6.1 NW on Top-180 -> Top-96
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
    hits.sort(key=lambda h: (0.50 * h["nw_norm"] + 0.35 * h["ident"] + 0.15 * h["cov"]), reverse=True)
    top96 = hits[:96]

    # Exact frozen T0 v2 scoring (ZERO tuning on POST22_47!)
    for h in top96:
        t = G_TRAINS[h["idx"]]
        pred, mm, ev = eval_compact(Lq, t, h["mapping_1d"], q_e)
        pg = compute_pair_geometry_score(q_edges, q_pp, t, h["mapping_1d"])
        _, skel_cov = GEXT.stem_skeleton_corridor_bonus(Lq, q_stems, t["length"], G_TSTEMS[h["idx"]])
        h["eval_1d"] = ev
        h["pair_geom"] = pg
        h["skel_cov"] = skel_cov
        h["pred_c1"] = pred[:, 2, :]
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

    top_c2f = sorted(top24, key=lambda h: h["score_2d_skel_cons"], reverse=True)[:10]
    for h in top_c2f:
        t = G_TRAINS[h["idx"]]
        m_c2f, _ = coarse_to_fine_pair_realign(
            qseq, q_edges, q_pp, q_stems, t, G_TSTEMS[h["idx"]], h["mapping_1d"]
        )
        _, mm_c2f, ev_c2f = eval_compact(Lq, t, m_c2f, q_e)
        pg_c2f = compute_pair_geometry_score(q_edges, q_pp, t, m_c2f)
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
        "pdb_id": q_e["pdb_id"],
        "length": Lq,
        "n_chains_manifest": q_e["n_chains_manifest"],
        "strictly_novel": q_e["strictly_novel_vs_pre2021"],
        "v05_B0_ref": q_e["v05_B0_ref"],
        "B0_1d_r1": {"tid": by_1d[0]["tid"], **by_1d[0]["eval_1d"], "ident": by_1d[0]["ident"]},
        "B0_1d_best4": min((h["eval_1d"] for h in by_1d[:4]), key=lambda e: e["rmsd_3bead"]),
        "B0_1d_ora96": min((h["eval_1d"] for h in by_1d), key=lambda e: e["rmsd_3bead"]),
        "B1_2d_skel_r1": {"tid": by_2d[0]["tid"], **by_2d[0]["eval_1d"], "ident": by_2d[0]["ident"]},
        "B1_2d_skel_best4": min((h["eval_1d"] for h in by_2d[:4]), key=lambda e: e["rmsd_3bead"]),
        "B3_c2f_r1": {"tid": by_cons[0]["tid"], **by_cons[0]["eval_c2f"], "accepted": by_cons[0]["c2f_accepted"]},
        "B3_c2f_best4": min((h["eval_c2f"] for h in by_cons[:4]), key=lambda e: e["rmsd_3bead"]),
    }


def main():
    t0 = time.time()
    with open(ROOT / "shared_corpus/train_templates.pkl", "rb") as f:
        all_trains = pickle.load(f)
    # Strictly <= 2021-09-30 template pool ONLY!
    trains = [t for t in all_trains if t["release_date"] and t["release_date"] <= "2021-09-30"]
    with open(ROOT / "shared_corpus_post22_47/post22_47_queries.pkl", "rb") as f:
        queries = pickle.load(f)

    # Zero-overlap guard
    assert len({t["pdb_id"] for t in trains} & {q["pdb_id"] for q in queries}) == 0

    print(f"Running RNAfold -p on {len(queries)} POST22_47 queries...")
    with ProcessPoolExecutor(max_workers=16) as ex:
        ss_map = dict(ex.map(run_rnafold_one, [(q["tid"], q["seq"]) for q in queries]))
    with open(OUT_DIR / "post22_47_rnafold_bpp.pkl", "wb") as f:
        pickle.dump(ss_map, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"Running zero-shot frozen T0 v2 on {len(queries)} POST22_47 queries x {len(trains)} le2021-09-30 templates...")
    with ProcessPoolExecutor(max_workers=24, initializer=init_worker, initargs=(trains,)) as ex:
        results = list(ex.map(process_one_post22, [(q, ss_map[q["tid"]]) for q in queries]))

    def summarize(sub, name):
        out = {"subset": name, "n": len(sub)}
        for k in ["B0_1d_r1", "B0_1d_best4", "B0_1d_ora96", "B1_2d_skel_r1", "B1_2d_skel_best4", "B3_c2f_r1", "B3_c2f_best4"]:
            out[k] = {
                "full_rmsd_mean": round(float(np.mean([r[k]["rmsd_3bead"] for r in sub])), 4),
                "full_rmsd_med": round(float(np.median([r[k]["rmsd_3bead"] for r in sub])), 4),
                "mapped_rmsd_mean": round(float(np.mean([r[k]["rmsd_mapped_3bead"] for r in sub if r[k]["rmsd_mapped_3bead"] is not None])), 4),
                "tm_mean": round(float(np.mean([r[k]["tm_c1"] for r in sub])), 4),
                "lddt_mean": round(float(np.mean([r[k]["lddt_c1"] for r in sub])), 4),
            }
        # Also include Protenix v0.5.0 reference on the same subset
        v05 = [r["v05_B0_ref"] for r in sub if r.get("v05_B0_ref")]
        if v05:
            out["Protenix_v05_ref"] = {
                "rmsd_mean": round(float(np.mean([x["rmsd"] for x in v05])), 4),
                "rmsd_med": round(float(np.median([x["rmsd"] for x in v05])), 4),
                "tm_mean": round(float(np.mean([x["tm"] for x in v05])), 4),
                "lddt_mean": round(float(np.mean([x["lddt"] for x in v05])), 4),
            }
        return out

    single_chain = [r for r in results if r["n_chains_manifest"] == 1]
    novel_sc = [r for r in single_chain if r["strictly_novel"]]
    homol_sc = [r for r in single_chain if not r["strictly_novel"]]

    summary = {
        "elapsed_sec": round(time.time() - t0, 2),
        "n_le2021_templates": len(trains),
        "ALL47": summarize(results, "ALL47"),
        "SINGLE_CHAIN_29": summarize(single_chain, "SINGLE_CHAIN_29"),
        "SC_HOMOLOG_12": summarize(homol_sc, "SC_HOMOLOG_12"),
        "SC_STRICTLY_NOVEL_17": summarize(novel_sc, "SC_STRICTLY_NOVEL_17"),
    }
    with open(OUT_DIR / "post22_zero_shot_t0v2_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    with open(OUT_DIR / "post22_zero_shot_t0v2_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
