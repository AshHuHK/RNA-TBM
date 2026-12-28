#!/usr/bin/env python3
"""Build unified, strictly leak-free RNA TBM Upper-Bound Benchmark Corpus (Stage T).

Reads strictly read-only from:
  /inspire/ssd/project/sais-bio/public/xiangwenkai/data/rebuilt_modified/protenix_prepared/

Outputs to:
  /inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_tbm_upperbound_20261225/shared_corpus/
"""
from __future__ import annotations

import gzip
import json
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

REBUILT_DIR = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai/data/rebuilt_modified/protenix_prepared")
BIO_DIR = REBUILT_DIR / "rna_bioassembly"
OUT_DIR = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_tbm_upperbound_20261225/shared_corpus")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Exact 39 audited validation queries & v9.6.1 PlanB_neff rank-1 reference from
# Obsidian Vault/EVALUATION_v961_pipeline_audit.md (§2.1)
V961_VAL_REF = [
    {"qid": "9ljn_1", "len": 71,  "v961_tpl": "3ivn_1",  "v961_ident": 0.690, "v961_cov": 0.944, "v961_rmsd": 2.68},
    {"qid": "9iwf_1", "len": 69,  "v961_tpl": "3ivn_1",  "v961_ident": 0.754, "v961_cov": 0.942, "v961_rmsd": 3.24},
    {"qid": "9yck_3", "len": 39,  "v961_tpl": "6sdw_2",  "v961_ident": 0.462, "v961_cov": 0.872, "v961_rmsd": 3.58},
    {"qid": "9lel_1", "len": 476, "v961_tpl": "9l0r_1",  "v961_ident": 0.792, "v961_cov": 0.794, "v961_rmsd": 4.23},
    {"qid": "8znq_1", "len": 30,  "v961_tpl": "1ykv_2",  "v961_ident": 0.700, "v961_cov": 1.000, "v961_rmsd": 4.34},
    {"qid": "9ybn_3", "len": 24,  "v961_tpl": "8ffi_3",  "v961_ident": 0.667, "v961_cov": 0.833, "v961_rmsd": 4.57},
    {"qid": "9hro_1", "len": 35,  "v961_tpl": "1ebr_1",  "v961_ident": 0.686, "v961_cov": 0.829, "v961_rmsd": 4.81},
    {"qid": "9xzq_1", "len": 71,  "v961_tpl": "4kr3_2",  "v961_ident": 0.761, "v961_cov": 0.986, "v961_rmsd": 4.93},
    {"qid": "9od4_1", "len": 23,  "v961_tpl": "9imb_2",  "v961_ident": 0.522, "v961_cov": 1.000, "v961_rmsd": 5.71},
    {"qid": "9rwz_4", "len": 24,  "v961_tpl": "9cmp_1",  "v961_ident": 0.917, "v961_cov": 0.917, "v961_rmsd": 5.84},
    {"qid": "9ycm_3", "len": 39,  "v961_tpl": "2n6s_1",  "v961_ident": 0.667, "v961_cov": 0.821, "v961_rmsd": 6.57},
    {"qid": "9ybn_2", "len": 24,  "v961_tpl": "3cz3_2",  "v961_ident": 0.625, "v961_cov": 0.750, "v961_rmsd": 6.60},
    {"qid": "9vtp_1", "len": 60,  "v961_tpl": "6pig_1",  "v961_ident": 0.733, "v961_cov": 0.933, "v961_rmsd": 7.28},
    {"qid": "9kgg_1", "len": 267, "v961_tpl": "1y0q_1",  "v961_ident": 0.618, "v961_cov": 0.828, "v961_rmsd": 7.47},
    {"qid": "9jgm_1", "len": 105, "v961_tpl": "6cb3_1",  "v961_ident": 0.676, "v961_cov": 0.886, "v961_rmsd": 8.41},
    {"qid": "21cb_2", "len": 61,  "v961_tpl": "8sch_1",  "v961_ident": 0.590, "v961_cov": 0.934, "v961_rmsd": 10.02},
    {"qid": "9e75_1", "len": 165, "v961_tpl": "9ely_1",  "v961_ident": 0.758, "v961_cov": 0.982, "v961_rmsd": 10.25},
    {"qid": "21cq_1", "len": 64,  "v961_tpl": "8sch_1",  "v961_ident": 0.562, "v961_cov": 0.922, "v961_rmsd": 10.71},
    {"qid": "9obm_1", "len": 73,  "v961_tpl": "2l3j_2",  "v961_ident": 0.521, "v961_cov": 0.890, "v961_rmsd": 11.34},
    {"qid": "9vhe_4", "len": 65,  "v961_tpl": "8inb_2",  "v961_ident": 0.554, "v961_cov": 0.815, "v961_rmsd": 11.89},
    {"qid": "9rwz_6", "len": 120, "v961_tpl": "6zvk_50", "v961_ident": 0.575, "v961_cov": 0.917, "v961_rmsd": 11.89},
    {"qid": "9e74_1", "len": 255, "v961_tpl": "9g7c_1",  "v961_ident": 0.596, "v961_cov": 0.804, "v961_rmsd": 12.34},
    {"qid": "9g4q_1", "len": 52,  "v961_tpl": "1y26_1",  "v961_ident": 0.692, "v961_cov": 0.981, "v961_rmsd": 12.84},
    {"qid": "9g4r_1", "len": 47,  "v961_tpl": "5kpy_1",  "v961_ident": 0.617, "v961_cov": 0.979, "v961_rmsd": 13.79},
    {"qid": "9rvp_2", "len": 34,  "v961_tpl": "7d7w_1",  "v961_ident": 0.618, "v961_cov": 1.000, "v961_rmsd": 15.30},
    {"qid": "9mme_1", "len": 580, "v961_tpl": "9j3t_1",  "v961_ident": 0.529, "v961_cov": 0.890, "v961_rmsd": 17.73},
    {"qid": "9s1f_1", "len": 132, "v961_tpl": "2n1q_1",  "v961_ident": 0.583, "v961_cov": 0.939, "v961_rmsd": 18.13},
    {"qid": "9zcc_1", "len": 730, "v961_tpl": "7ptl_1",  "v961_ident": 0.574, "v961_cov": 0.900, "v961_rmsd": 18.32},
    {"qid": "21kl_2", "len": 37,  "v961_tpl": "1kpy_1",  "v961_ident": 0.649, "v961_cov": 0.811, "v961_rmsd": 18.97},
    {"qid": "9ebp_1", "len": 81,  "v961_tpl": "6cu1_1",  "v961_ident": 0.617, "v961_cov": 0.914, "v961_rmsd": 18.98},
    {"qid": "9g4p_2", "len": 33,  "v961_tpl": "5xtm_2",  "v961_ident": 0.788, "v961_cov": 0.939, "v961_rmsd": 20.97},
    {"qid": "9g4p_1", "len": 35,  "v961_tpl": "1hwq_1",  "v961_ident": 0.629, "v961_cov": 0.714, "v961_rmsd": 21.59},
    {"qid": "9nln_3", "len": 114, "v961_tpl": "8uyp_1",  "v961_ident": 0.649, "v961_cov": 0.939, "v961_rmsd": 24.20},
    {"qid": "9t56_3", "len": 79,  "v961_tpl": "1gtr_1",  "v961_ident": 0.595, "v961_cov": 0.823, "v961_rmsd": 24.56},
    {"qid": "9cfn_1", "len": 59,  "v961_tpl": "6g7z_2",  "v961_ident": 0.542, "v961_cov": 0.831, "v961_rmsd": 26.51},
    {"qid": "9t74_1", "len": 51,  "v961_tpl": "6ltr_2",  "v961_ident": 0.471, "v961_cov": 0.980, "v961_rmsd": 27.14},
    {"qid": "9t56_2", "len": 111, "v961_tpl": "6jdv_2",  "v961_ident": 0.595, "v961_cov": 0.964, "v961_rmsd": 34.51},
    {"qid": "9k2z_2", "len": 358, "v961_tpl": "7n3o_2",  "v961_ident": 0.436, "v961_cov": 0.656, "v961_rmsd": 45.49},
    {"qid": "9xcf_2", "len": 185, "v961_tpl": "9g7c_1",  "v961_ident": 0.595, "v961_cov": 0.951, "v961_rmsd": 103.92},
]

WC_PAIRS = {("A", "U"), ("U", "A"), ("G", "C"), ("C", "G"), ("G", "U"), ("U", "G")}
BASE_ATOMS = {"N9", "N1", "C2", "C4", "C5", "C6", "N3", "C8", "N7", "O6", "N6", "O4", "N4", "O2", "N2"}


def _dihedral(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    n1 = np.linalg.norm(b1)
    if n1 < 1e-6:
        return np.nan
    b1 = b1 / n1
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    nv, nw = np.linalg.norm(v), np.linalg.norm(w)
    if nv < 1e-6 or nw < 1e-6:
        return np.nan
    x = np.dot(v, w)
    y = np.dot(np.cross(b1, v), w)
    return float(np.arctan2(y, x))


def _compute_eta_theta(coords_3bead: np.ndarray) -> np.ndarray:
    """Compute RNA backbone virtual dihedrals (eta, theta) in radians, shape (L, 2)."""
    L = coords_3bead.shape[0]
    et = np.full((L, 2), np.nan, dtype=np.float32)
    P = coords_3bead[:, 0, :]
    C4 = coords_3bead[:, 1, :]
    for i in range(L):
        if i > 0 and i + 1 < L:
            pts = (C4[i - 1], P[i], C4[i], P[i + 1])
            if all(np.all(np.isfinite(x)) for x in pts):
                et[i, 0] = _dihedral(*pts)
        if i + 1 < L:
            pts = (P[i], C4[i], P[i + 1], C4[i + 1])
            if all(np.all(np.isfinite(x)) for x in pts):
                et[i, 1] = _dihedral(*pts)
    return et


def _extract_native_3d_contacts(seq: str, coords_3bead: np.ndarray, base_vec: np.ndarray, base_ctr: np.ndarray):
    """Fast vectorized 3D geometric base-pair (cWW vs non-canonical) & base-stacking extractor."""
    L = len(seq)
    c1 = coords_3bead[:, 2, :]
    valid = np.all(np.isfinite(c1), axis=1)
    if L > 1000 or valid.sum() < 6:
        return {
            "bp_cww": np.zeros((0, 2), dtype=np.int16),
            "bp_nc": np.zeros((0, 2), dtype=np.int16),
            "stacks": np.zeros((0, 2), dtype=np.int16),
            "paired_mask": np.zeros(L, dtype=np.bool_),
        }
    bv_ok = valid & np.all(np.isfinite(base_ctr), axis=1) & np.all(np.isfinite(base_vec), axis=1)
    idx_ok = np.where(bv_ok)[0]
    if len(idx_ok) < 4:
        return {
            "bp_cww": np.zeros((0, 2), dtype=np.int16),
            "bp_nc": np.zeros((0, 2), dtype=np.int16),
            "stacks": np.zeros((0, 2), dtype=np.int16),
            "paired_mask": np.zeros(L, dtype=np.bool_),
        }
    C1 = c1[idx_ok]
    BC = base_ctr[idx_ok]
    BV = base_vec[idx_ok]
    diff_bc = BC[:, None, :] - BC[None, :, :]
    d_bc2 = np.sum(diff_bc * diff_bc, axis=-1)

    # Candidate pairs with d_bc <= 8.5 A and seq sep >= 3
    sep = idx_ok[None, :] - idx_ok[:, None]
    cand_a, cand_b = np.where((sep >= 3) & (d_bc2 <= 8.5 * 8.5) & (d_bc2 >= 4.0))
    cww_list, nc_list = [], []
    if len(cand_a) > 0:
        d_c1 = np.linalg.norm(C1[cand_a] - C1[cand_b], axis=1)
        d_bc = np.sqrt(d_bc2[cand_a, cand_b])
        v_ij = BC[cand_b] - BC[cand_a]
        u_ij = v_ij / d_bc[:, None]
        f1 = np.sum(BV[cand_a] * u_ij, axis=1)
        f2 = np.sum(BV[cand_b] * (-u_ij), axis=1)
        ok_bp = (d_c1 >= 7.0) & (d_c1 <= 14.0) & (f1 > 0.15) & (f2 > 0.15)
        for k in np.where(ok_bp)[0]:
            i = int(idx_ok[cand_a[k]])
            j = int(idx_ok[cand_b[k]])
            is_wc = (seq[i], seq[j]) in WC_PAIRS
            if is_wc and 8.5 <= d_c1[k] <= 12.5 and d_bc[k] <= 7.2 and f1[k] > 0.35 and f2[k] > 0.35:
                cww_list.append((i, j))
            elif d_bc[k] <= 7.8:
                nc_list.append((i, j))

    sa, sb = np.where((sep >= 1) & (d_bc2 >= 2.8 * 2.8) & (d_bc2 <= 5.2 * 5.2))
    stack_arr = np.stack([idx_ok[sa], idx_ok[sb]], axis=1).astype(np.int16) if len(sa) > 0 else np.zeros((0, 2), dtype=np.int16)

    paired_mask = np.zeros(L, dtype=np.bool_)
    for i, j in cww_list:
        paired_mask[i] = True
        paired_mask[j] = True

    return {
        "bp_cww": np.array(cww_list, dtype=np.int16).reshape(-1, 2),
        "bp_nc": np.array(nc_list, dtype=np.int16).reshape(-1, 2),
        "stacks": stack_arr,
        "paired_mask": paired_mask,
    }


def _extract_chain_coords(aa, chain_mask: np.ndarray, L: int):
    """Fully vectorized NumPy coordinate & base-vector extraction."""
    coords = np.full((L, 3, 3), np.nan, dtype=np.float32)
    base_ctr = np.full((L, 3), np.nan, dtype=np.float32)
    base_vec = np.full((L, 3), np.nan, dtype=np.float32)

    m = chain_mask & (aa.is_resolved == 1)
    if not np.any(m):
        return coords, base_ctr, base_vec, 0

    res_ids = aa.label_seq_id[m].astype(np.int32) - 1
    in_rng = (res_ids >= 0) & (res_ids < L)
    if not np.any(in_rng):
        return coords, base_ctr, base_vec, 0

    res_ids = res_ids[in_rng]
    atom_names = aa.atom_name[m][in_rng]
    xyz = aa.coord[m][in_rng]

    for b_idx, aname in enumerate(("P", "C4'", "C1'")):
        bm = (atom_names == aname)
        if np.any(bm):
            coords[res_ids[bm], b_idx] = xyz[bm]

    # Fast base centroid via np.add.at on base atoms
    base_m = np.isin(atom_names, list(BASE_ATOMS))
    if np.any(base_m):
        br = res_ids[base_m]
        bxyz = xyz[base_m]
        base_sum = np.zeros((L, 3), dtype=np.float64)
        base_cnt = np.zeros(L, dtype=np.int32)
        np.add.at(base_sum, br, bxyz)
        np.add.at(base_cnt, br, 1)
        has_b = base_cnt > 0
        base_ctr[has_b] = (base_sum[has_b] / base_cnt[has_b, None]).astype(np.float32)
        has_c1 = np.all(np.isfinite(coords[:, 2, :]), axis=1) & has_b
        vec = base_ctr[has_c1] - coords[has_c1, 2, :]
        nrm = np.linalg.norm(vec, axis=1, keepdims=True)
        ok = nrm[:, 0] > 1e-4
        idx_ok = np.where(has_c1)[0][ok]
        base_vec[idx_ok] = (vec[ok] / nrm[ok]).astype(np.float32)

    n_c1 = int(np.sum(np.all(np.isfinite(coords[:, 2, :]), axis=1)))
    return coords, base_ctr, base_vec, n_c1


def process_one_pdb(args: tuple[str, bool, set[str] | None]):
    pdb_id, keep_all_chains, target_entities = args
    p = BIO_DIR / f"{pdb_id}.pkl.gz"
    if not p.exists():
        return []
    try:
        with gzip.open(p, "rb") as f:
            d = pickle.load(f)
    except Exception:
        return []

    ent_types = d.get("entity_poly_type", {})
    seqs = d.get("sequences", {})
    aa = d.get("atom_array")
    if aa is None:
        return []

    rel_date = str(d.get("release_date", ""))
    resolution = d.get("resolution", None)
    try:
        resolution = float(resolution) if resolution is not None else None
    except Exception:
        resolution = None

    aa_ent = aa.label_entity_id.astype(str)
    aa_ch = aa.chain_id.astype(str)
    entries = []

    for ent_id, ptype in ent_types.items():
        if ptype != "polyribonucleotide":
            continue
        if target_entities is not None and ent_id not in target_entities:
            continue
        seq = str(seqs.get(ent_id, "")).upper().replace("T", "U")
        L = len(seq)
        if L < 10:
            continue
        m_ent = (aa_ent == str(ent_id))
        if not np.any(m_ent):
            continue
        chains = sorted(set(aa_ch[m_ent].tolist()))
        chain_records = []
        for ch in chains:
            coords, base_ctr, base_vec, n_c1 = _extract_chain_coords(aa, m_ent & (aa_ch == ch), L)
            cov = n_c1 / float(L)
            if cov >= 0.50 or target_entities is not None:
                chain_records.append((n_c1, ch, coords, base_ctr, base_vec, cov))
        if not chain_records:
            continue
        # Sort by highest resolved C1' count, then chain_id
        chain_records.sort(key=lambda x: (-x[0], x[1]))
        best_n_c1, best_ch, best_coords, best_bc, best_bv, best_cov = chain_records[0]

        eta_theta = _compute_eta_theta(best_coords)
        contacts = _extract_native_3d_contacts(seq, best_coords, best_bv, best_bc)

        rec = {
            "tid": f"{pdb_id}_{ent_id}",
            "pdb_id": pdb_id,
            "entity_id": str(ent_id),
            "chain_id": best_ch,
            "seq": seq,
            "length": L,
            "c1_cov": round(best_cov, 4),
            "n_c1": best_n_c1,
            "release_date": rel_date,
            "resolution": resolution,
            "coords_3bead": best_coords,   # (L, 3, 3) float32: P, C4', C1'
            "eta_theta": eta_theta,        # (L, 2) float32
            "bp_cww": contacts["bp_cww"],
            "bp_nc": contacts["bp_nc"],
            "stacks": contacts["stacks"],
            "paired_mask": contacts["paired_mask"],
        }
        if keep_all_chains:
            rec["all_chains"] = [
                {"chain_id": ch, "n_c1": n_c1, "c1_cov": round(cov, 4), "coords_3bead": coords}
                for (n_c1, ch, coords, _, _, cov) in chain_records
            ]
        entries.append(rec)
    return entries


def main():
    t0 = time.time()
    train_pdbs = [l.strip() for l in open(REBUILT_DIR / "rna_train_pdb_list_filtered.txt") if l.strip()]
    train_date_set = set(l.strip() for l in open(REBUILT_DIR / "rna_train_pdb_list_train.txt") if l.strip())
    val_pdbs = [l.strip() for l in open(REBUILT_DIR / "rna_val_pdb_list_filtered.txt") if l.strip()]

    overlap = set(train_pdbs) & set(val_pdbs)
    assert len(overlap) == 0, f"LEAKAGE: train-val overlap = {overlap}"

    # Group 39 val queries by pdb_id
    val_target_map: dict[str, set[str]] = {}
    for row in V961_VAL_REF:
        pid, eid = row["qid"].split("_")
        val_target_map.setdefault(pid, set()).add(eid)

    print(f"Building Stage T corpus: {len(train_pdbs)} train PDBs, {len(val_target_map)} val PDBs ({len(V961_VAL_REF)} queries)...")

    # Extract val queries (keep all chains for Bug#3 multi-chain disambiguation)
    val_tasks = [(pid, True, eids) for pid, eids in sorted(val_target_map.items())]
    val_entries = {}
    with ProcessPoolExecutor(max_workers=16) as ex:
        for res in ex.map(process_one_pdb, val_tasks):
            for e in res:
                val_entries[e["tid"]] = e

    # Verify all 39 exact val queries
    ref_map = {r["qid"]: r for r in V961_VAL_REF}
    ordered_val = []
    for r in V961_VAL_REF:
        qid = r["qid"]
        assert qid in val_entries, f"Missing val query {qid}"
        e = val_entries[qid]
        assert e["length"] == r["len"], f"Length mismatch for {qid}: {e['length']} vs {r['len']}"
        e["v961_ref"] = r
        ordered_val.append(e)

    # Extract all 5715 train PDBs in parallel across 64 CPUs
    train_tasks = [(pid, False, None) for pid in train_pdbs]
    train_entries = []
    with ProcessPoolExecutor(max_workers=64) as ex:
        for res in ex.map(process_one_pdb, train_tasks, chunksize=16):
            for e in res:
                e["in_train_date"] = e["pdb_id"] in train_date_set
                train_entries.append(e)

    train_entries.sort(key=lambda x: x["tid"])
    train_pdb_set = {e["pdb_id"] for e in train_entries}
    val_pdb_set = {e["pdb_id"] for e in ordered_val}
    assert len(train_pdb_set & val_pdb_set) == 0, "LEAKAGE detected after extraction!"

    # Also verify all 36 unique v961 rank-1 templates exist in train_entries!
    train_tid_set = {e["tid"] for e in train_entries}
    missing_v961_tpls = [r["v961_tpl"] for r in V961_VAL_REF if r["v961_tpl"] not in train_tid_set]

    unique_train_seqs = sorted({e["seq"] for e in train_entries})
    le2021_entries = [e for e in train_entries if e["release_date"] and e["release_date"] <= "2021-09-30"]
    in_date_entries = [e for e in train_entries if e["in_train_date"]]

    with open(OUT_DIR / "train_templates.pkl", "wb") as f:
        pickle.dump(train_entries, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(OUT_DIR / "val_queries_39.pkl", "wb") as f:
        pickle.dump(ordered_val, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(OUT_DIR / "v961_reference_39.json", "w") as f:
        json.dump(V961_VAL_REF, f, indent=2)

    stats = {
        "elapsed_sec": round(time.time() - t0, 2),
        "train_pdb_list_count": len(train_pdbs),
        "train_pdb_extracted": len(train_pdb_set),
        "train_entity_entries": len(train_entries),
        "train_unique_sequences": len(unique_train_seqs),
        "train_in_date_entries": len(in_date_entries),
        "train_release_le20210930_entries": len(le2021_entries),
        "val_queries_count": len(ordered_val),
        "val_unique_pdbs": len(val_pdb_set),
        "train_val_pdb_overlap": 0,
        "missing_v961_rank1_templates": missing_v961_tpls,
        "val_release_dates_min_max": [
            min(e["release_date"] for e in ordered_val),
            max(e["release_date"] for e in ordered_val),
        ],
        "v961_rank1_mean_rmsd": round(float(np.mean([r["v961_rmsd"] for r in V961_VAL_REF])), 4),
        "v961_rank1_median_rmsd": round(float(np.median([r["v961_rmsd"] for r in V961_VAL_REF])), 4),
    }
    with open(OUT_DIR / "corpus_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
