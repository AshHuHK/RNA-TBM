#!/usr/bin/env python3
"""Build strictly zero-leakage external generalization corpus: POST22_47 (47 post-2021 RNAs)
matched against ONLY the <=2021-09-30 subset (4,966 templates) of shared_corpus/train_templates.pkl.

Strictly read-only on upstream mmcif/ & manifests.
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import gemmi

ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_tbm_upperbound_20261225")
OUT_DIR = ROOT / "shared_corpus_post22_47"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MMCIF_DIR = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai/data/rebuilt_modified/mmcif")
P22_JSON = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_protenix_v2_rna_20261224/STAGE0B_POST22_47_V2_ZEROSHOT.json")
MAN_JSON = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_rfm_lw_ssadapter_20261221/wave19_overnight_nm_sprint_20261223/POST22_OMNI_LARGE_MANIFEST.json")

RES3_TO_1 = {
    "A": "A", "ADE": "A", "AMP": "A", "DA": "A",
    "C": "C", "CYT": "C", "CMP": "C", "DC": "C",
    "G": "G", "GUA": "G", "GMP": "G", "DG": "G",
    "U": "U", "URA": "U", "UMP": "U", "DT": "U", "T": "U",
}


def extract_one_post22(rec: tuple[dict, dict]) -> dict | None:
    p22_row, man_row = rec
    pdb = p22_row["pdb"].lower()
    cif_path = MMCIF_DIR / f"{pdb}.cif"
    if not cif_path.exists():
        cif_path = MMCIF_DIR / f"{pdb.upper()}.cif"
    if not cif_path.exists():
        return None
    target_seq = man_row["seqs"][0].upper().replace("T", "U")
    L = len(target_seq)

    st = gemmi.read_structure(str(cif_path))
    model = st[0]

    # Collect all matching RNA chains
    all_chains = []
    for ch in model:
        # Filter nucleic acid residues
        rna_res = []
        for res in ch:
            if res.het_flag == "H":
                # Could be modified nucleotide with C1'
                if res.find_atom("C1'", "*") is None:
                    continue
            if res.find_atom("C1'", "*") is None and res.find_atom("C4'", "*") is None:
                continue
            rna_res.append(res)
        if not rna_res:
            continue
        # Match by length or sequence similarity
        ch_seq = "".join(RES3_TO_1.get(r.name.strip().upper(), "N") for r in rna_res)
        if len(rna_res) == L or abs(len(rna_res) - L) <= max(4, int(0.15 * L)):
            # Align rna_res to target_seq using label_seq if within 1..L, else Bio NW
            coords = np.full((L, 3, 3), np.nan, dtype=np.float32)
            seq_ids = [r.label_seq for r in rna_res]
            if all(s is not None and 1 <= s <= L for s in seq_ids) and len(set(seq_ids)) == len(seq_ids):
                for r in rna_res:
                    idx = r.label_seq - 1
                    for b_i, an in enumerate(("P", "C4'", "C1'")):
                        a = r.find_atom(an, "*")
                        if a is not None:
                            coords[idx, b_i] = [a.pos.x, a.pos.y, a.pos.z]
            else:
                from Bio.Align import PairwiseAligner
                aln = PairwiseAligner(mode="global", match_score=2, mismatch_score=-1, open_gap_score=-4, extend_gap_score=-0.5)
                best = aln.align(target_seq, ch_seq)[0]
                for (qs, qe), (cs, ce) in zip(best.aligned[0], best.aligned[1]):
                    for k in range(qe - qs):
                        r = rna_res[cs + k]
                        idx = qs + k
                        for b_i, an in enumerate(("P", "C4'", "C1'")):
                            a = r.find_atom(an, "*")
                            if a is not None:
                                coords[idx, b_i] = [a.pos.x, a.pos.y, a.pos.z]
            n_c1 = int(np.sum(np.all(np.isfinite(coords[:, 2, :]), axis=1)))
            if n_c1 >= int(0.5 * L):
                all_chains.append({
                    "chain_id": ch.name,
                    "n_c1": n_c1,
                    "c1_cov": round(n_c1 / float(L), 4),
                    "coords_3bead": coords,
                })

    if not all_chains:
        return None
    all_chains.sort(key=lambda x: (-x["n_c1"], x["chain_id"]))
    return {
        "tid": f"{pdb}_1",
        "pdb_id": pdb,
        "chain_id": all_chains[0]["chain_id"],
        "seq": target_seq,
        "length": L,
        "release_date": man_row.get("release_date", ""),
        "strictly_novel_vs_pre2021": bool(p22_row.get("strictly_novel_vs_pre2021", False)),
        "context": p22_row.get("context", "pure_mono"),
        "n_chains_manifest": int(p22_row.get("n_chains", 1)),
        "coords_3bead": all_chains[0]["coords_3bead"],
        "all_chains": all_chains,
        "v05_B0_ref": p22_row.get("v05_B0"),
        "v05_V41_B1_ref": p22_row.get("v05_V41_B1"),
        "v2_c10_ref": p22_row.get("v2_c10"),
    }


def main():
    t0 = time.time()
    p22 = json.load(open(P22_JSON))["per_target"]
    man = {t["pdb"].lower(): t for t in json.load(open(MAN_JSON))["targets"]}

    # Keep single-chain (n_chains == 1) or all 47 (recording n_chains_manifest cleanly)
    tasks = [(row, man[row["pdb"].lower()]) for row in p22]
    with ProcessPoolExecutor(max_workers=16) as ex:
        extracted = [x for x in ex.map(extract_one_post22, tasks) if x is not None]

    # Verify ZERO overlap with le2021-09-30 train templates
    with open(ROOT / "shared_corpus/train_templates.pkl", "rb") as f:
        trains = pickle.load(f)
    le2021_pdbs = {t["pdb_id"] for t in trains if t["release_date"] and t["release_date"] <= "2021-09-30"}
    p22_pdbs = {e["pdb_id"] for e in extracted}
    assert len(le2021_pdbs & p22_pdbs) == 0, f"OVERLAP: {le2021_pdbs & p22_pdbs}"

    # Check single-chain subset vs multi-chain
    single_chain = [e for e in extracted if e["n_chains_manifest"] == 1]
    novel_sc = [e for e in single_chain if e["strictly_novel_vs_pre2021"]]

    with open(OUT_DIR / "post22_47_queries.pkl", "wb") as f:
        pickle.dump(extracted, f, protocol=pickle.HIGHEST_PROTOCOL)

    stats = {
        "elapsed_sec": round(time.time() - t0, 2),
        "n_extracted": len(extracted),
        "n_single_chain": len(single_chain),
        "n_single_chain_strictly_novel": len(novel_sc),
        "n_le2021_train_pdbs": len(le2021_pdbs),
        "overlap_with_le2021_train": 0,
        "min_release_date": min(e["release_date"] for e in extracted),
        "max_release_date": max(e["release_date"] for e in extracted),
    }
    with open(OUT_DIR / "post22_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
