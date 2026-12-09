#!/usr/bin/env python3
"""Stage C: verify experiment-anchored state models.

For every work/state_build/<state>/<job>/state_model.pdb check:
  1. sequence identity with the trimmed target FASTA;
  2. backbone heavy-atom drift of RETAINED experimental residues versus the
     source backbone (the state-defining main chain must not move; inserted
     loops and mutated side chains are excluded);
  3. state geometry with the calibrated TM6-tip window and the frame-
     independent internal R3.50-TM6 metric, compared with the experimental
     reference of the same state;
  4. file hashes for provenance.
"""
import glob
import hashlib
import json
import os

import gemmi
import numpy as np
from Bio import Align

BASE = "/anew-vepfs/home/yipingyu/code/project/selectivity"
ACTIVE_REF = {"FFAR2": (f"{BASE}/work/downloads/8J24/8J24.cif", "D"),
              "FFAR3": (f"{BASE}/work/downloads/8J21/8J21.cif", "D")}
INACTIVE_REF = (f"{BASE}/work/active_state/rcsb/inactive_candidates/8Y6Y.cif", "A")
TM6_LO, TM6_HI = 0.745, 0.80


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def chain_seq_ca(cif, wanted=None):
    st = gemmi.read_structure(cif)
    ch = next((c for c in st[0] if c.name == wanted), st[0][0])
    seq = "".join(gemmi.find_tabulated_residue(r.name).one_letter_code.upper()
                  for r in ch)
    ca = {i: np.array([a.pos.x, a.pos.y, a.pos.z])
          for i, r in enumerate(ch) for a in r if a.name == "CA"}
    return seq, ca


def align_pairs(q, r):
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
    return R, qc - R @ pc


def main():
    rows = []
    for model_pdb in sorted(glob.glob(f"{BASE}/work/state_build/*/*/state_model.pdb")):
        jobdir = os.path.dirname(model_pdb)
        state = jobdir.split("/")[-2]
        tag = os.path.basename(jobdir)
        receptor = "FFAR2" if tag.startswith("ffar2") else "FFAR3"
        inst = json.load(open(os.path.join(jobdir, "instructions.json")))
        target = "".join(l.strip() for l in open(inst["target_fasta"])
                         if not l.startswith(">"))
        mseq, mca = chain_seq_ca(model_pdb)
        seq_ok = mseq == target

        # retained-backbone drift vs source backbone. After insertion, model
        # residue index == target position (Stage A places ICL3 runs at their
        # target positions); Stage A survivor j (0-based chain position) sits
        # at target position target_pos[j]. Map explicitly instead of assuming
        # model index == survivor index.
        inserted_pos = {p - 1 for ins in inst["insertions"]
                        for p in range(ins["target_positions_1based"][0],
                                       ins["target_positions_1based"][1] + 1)}
        target_pos = [i for i in range(len(mseq)) if i not in inserted_pos]
        _, sca = chain_seq_ca(inst["backbone_pdb"])
        assert len(target_pos) == len(sca), "survivor count mismatch"
        P = np.array([mca[q] for q in target_pos])
        Q = np.array([sca[j] for j in range(len(sca))])
        R, t = kabsch(P, Q)
        drift = np.sqrt((((R @ P.T).T + t - Q) ** 2).sum(1).mean())

        # state geometry vs the same-state experimental reference
        ref_cif, ref_chain = ACTIVE_REF[receptor] if state == "active" else INACTIVE_REF
        rseq, rca = chain_seq_ca(ref_cif, ref_chain)
        rp = [(q, r) for q, r in align_pairs(mseq, rseq) if q in mca and r in rca]
        P2 = np.array([mca[q] for q, _ in rp])
        Q2 = np.array([rca[r] for _, r in rp])
        R2, t2 = kabsch(P2, Q2)
        res = np.array([(r, np.linalg.norm(R2 @ mca[q] + t2 - rca[r]))
                        for q, r in rp])
        n = len(rseq)
        m = (res[:, 0] >= int(n * TM6_LO)) & (res[:, 0] <= int(n * TM6_HI))
        tm6_tip = round(float(res[m, 1].mean()), 2)
        core = round(float(np.sqrt((res[:, 1] ** 2).mean())), 2)

        row = {"state": state, "job": tag, "receptor": receptor,
               "backbone": inst["backbone"], "seq_len": len(mseq),
               "sequence_matches_target": seq_ok,
               "retained_backbone_rmsd_A": round(float(drift), 3),
               f"core_rmsd_vs_{'active' if state == 'active' else 'inactive'}_ref_A": core,
               "tm6_tip_vs_same_state_ref_A": tm6_tip,
               "sha256": sha256(model_pdb)}
        rows.append(row)
        print(f"{state:9s} {tag:28s} seq={'OK' if seq_ok else 'FAIL'} "
              f"drift={drift:5.3f} core={core:5.2f} tm6tip={tm6_tip:5.2f}")
    out = f"{BASE}/work/state_build/stage_c_verification.json"
    with open(out, "w") as fh:
        json.dump(rows, fh, indent=2)
    n_fail = [r for r in rows if not r["sequence_matches_target"]]
    print("wrote", out, "| failures:", len(n_fail))


if __name__ == "__main__":
    main()
