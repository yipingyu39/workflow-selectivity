#!/usr/bin/env python3
"""Requirement #3: align every accepted state model to one common frame.

Reference frame: experimental active FFAR2 8J24 chain D. Fitting mask:
conserved TM-core CA pairs from global sequence alignment, excluding (i) the
first/last 6 residues (flexible termini), (ii) residues inside modeled ICL3
insertions (no experimental coordinates), and (iii) the TM6 cytoplasmic-tip
activation window (frac 0.745-0.80), which is state-moving and unsuitable for a
rigid fit between states. The same mask definition is applied to every
structure; per-structure transform matrix, fit RMSD and coverage are recorded.
"""
import glob
import json
import os

import gemmi
import numpy as np
from Bio import Align

BASE = "/anew-vepfs/home/yipingyu/code/project/selectivity"
FRAME_REF = (f"{BASE}/work/downloads/8J24/8J24.cif", "D")
OUT_DIR = f"{BASE}/work/state_build/common_frame"
TM6_LO, TM6_HI = 0.745, 0.80
TERMINAL = 6


def chain(cif, wanted=None):
    st = gemmi.read_structure(cif)
    return next((c for c in st[0] if c.name == wanted), st[0][0]), st


def seq_ca(ch):
    seq = "".join(gemmi.find_tabulated_residue(r.name).one_letter_code.upper()
                  for r in ch)
    ca = {}
    for i, r in enumerate(ch):
        a = next((x for x in r if x.name == "CA"), None)
        if a:
            ca[i] = np.array([a.pos.x, a.pos.y, a.pos.z])
    return seq, ca


def pairs(q, r):
    a = Align.PairwiseAligner()
    a.mode = "global"
    a.open_gap_score = -10
    a.extend_gap_score = -0.5
    al = a.align(q, r)[0].aligned
    return [x for b in zip(al[0], al[1]) for x in zip(range(*b[0]), range(*b[1]))]


def kabsch(P, Q):
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    t = qc - R @ pc
    return R, t


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    ref_ch, ref_st = chain(*FRAME_REF)
    ref_seq, ref_ca = seq_ca(ref_ch)
    n_ref = len(ref_seq)
    manifest = []
    for model in sorted(glob.glob(f"{BASE}/work/state_build/*/*/state_model.pdb")):
        jobdir = os.path.dirname(model)
        state, tag = jobdir.split("/")[-2:]
        inst = json.load(open(os.path.join(jobdir, "instructions.json")))
        inserted = {p - 1 for ins in inst["insertions"]
                    for p in range(ins["target_positions_1based"][0],
                                   ins["target_positions_1based"][1] + 1)}
        mch, mst = chain(model)
        mseq, mca = seq_ca(mch)
        pp = pairs(mseq, ref_seq)
        keep = [(q, r) for q, r in pp
                if q in mca and r in ref_ca
                and q not in inserted
                and TERMINAL <= q < len(mseq) - TERMINAL
                and not (int(n_ref * TM6_LO) <= r <= int(n_ref * TM6_HI))]
        P = np.array([mca[q] for q, _ in keep])
        Q = np.array([ref_ca[r] for _, r in keep])
        R, t = kabsch(P, Q)
        rmsd = float(np.sqrt((((R @ P.T).T + t - Q) ** 2).sum(1).mean()))
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, t

        # apply transform to every atom
        for model_obj in mst:
            for ch2 in model_obj:
                for res in ch2:
                    for atom in res:
                        v = R @ np.array([atom.pos.x, atom.pos.y, atom.pos.z]) + t
                        atom.pos = gemmi.Position(*v)
        out = os.path.join(OUT_DIR, f"{state}_{tag}_commonframe.cif")
        mst.make_mmcif_document().write_file(out)
        manifest.append({"state": state, "job": tag, "output": out,
                         "fit_pairs": len(keep), "fit_rmsd_A": round(rmsd, 3),
                         "transform": T.round(5).tolist()})
        print(f"{state:9s} {tag:28s} pairs={len(keep):3d} rmsd={rmsd:5.3f} -> {out}")
    with open(os.path.join(OUT_DIR, "alignment_manifest.json"), "w") as fh:
        json.dump({"reference": FRAME_REF, "mask": "TM core, no termini/ICL3/TM6 tip",
                   "records": manifest}, fh, indent=2)
    print("wrote", os.path.join(OUT_DIR, "alignment_manifest.json"))


if __name__ == "__main__":
    main()
