#!/usr/bin/env python3
"""Active/inactive conformation test via Kabsch core superposition (numpy).

Each model receptor is moved into the experimental active-reference frame
using conserved core CA pairs. Residual TM6 cytoplasmic displacement then
reports the canonical outward/inward activation movement without coordinate
origin confounding the result.
"""
import numpy as np
import gemmi
from Bio import Align

BASE = "/anew-vepfs/home/yipingyu/code/project/selectivity"


def chain(cif, wanted):
    st = gemmi.read_structure(cif)
    return next((c for c in st[0] if c.name == wanted), st[0][0])


def coords(ch):
    out, idx = {}, []
    for i, r in enumerate(ch):
        ca = next((a for a in r if a.name == "CA"), None)
        if ca:
            out[i] = np.array([ca.pos.x, ca.pos.y, ca.pos.z])
            idx.append(i)
    return out, idx


def pairs(qseq, rseq):
    a = Align.PairwiseAligner()
    a.mode = "global"
    a.open_gap_score = -10
    a.extend_gap_score = -0.5
    al = a.align(qseq, rseq)[0].aligned
    p = []
    for (q0, q1), (r0, r1) in zip(al[0], al[1]):
        p.extend(zip(range(q0, q1), range(r0, r1)))
    return p


def kabsch(P, Q):
    Pc, Qc = P.mean(0), Q.mean(0)
    X, Y = P - Pc, Q - Qc
    H = X.T @ Y
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1, 1, d])
    R = Vt.T @ D @ U.T
    return R, Qc - R @ Pc


def run(mobile_cif, mc, ref_cif, rc):
    mch, rch = chain(mobile_cif, mc), chain(ref_cif, rc)
    mseq, rseq = mch.get_polymer().make_one_letter_sequence(), rch.get_polymer().make_one_letter_sequence()
    mco, _ = coords(mch)
    rco, _ = coords(rch)
    pp = [(qi, ri) for qi, ri in pairs(mseq, rseq) if qi in mco and ri in rco]
    P = np.array([mco[q] for q, _ in pp])
    Q = np.array([rco[r] for _, r in pp])
    R, t = kabsch(P, Q)
    P_aligned = (R @ P.T).T + t
    core_rmsd = np.sqrt(((P_aligned - Q) ** 2).sum(1).mean())

    n = len(rseq)
    # TM6 approx reference-index window; verify by excluding loop-heavy edges
    tm6 = [(q, r) for q, r in pp if int(n * 0.58) <= r <= int(n * 0.70)]
    dev = []
    for q, r in tm6:
        mp = R @ mco[q] + t
        dev.append(np.linalg.norm(mp - rco[r]))
    dev = np.array(dev)
    # TM3 cytoplasmic end (3.50 region, reference index ~0.32-0.36) as control
    tm3 = [(q, r) for q, r in pp if int(n * 0.30) <= r <= int(n * 0.38)]
    d3 = [np.linalg.norm((R @ mco[q] + t) - rco[r]) for q, r in tm3]
    return core_rmsd, dev.mean(), dev.max(), np.median(dev), np.mean(d3), len(pp), len(dev)


def main():
    sets = [
        ("FFAR2", f"{BASE}/work/downloads/8J24/8J24.cif", "D",
         [("Gi cofold", f"{BASE}/work/active_state/af3_output/ffar2_wt_active_gi_cofold/ffar2_wt_active_gi_cofold_model.cif", "R"),
          ("inactive candidate", f"{BASE}/work/active_state/inactive_trimmed/ffar2_wt_inactive_core.cif", None)]),
        ("FFAR3", f"{BASE}/work/downloads/8J21/8J21.cif", "D",
         [("Gi cofold", f"{BASE}/work/active_state/af3_output/ffar3_wt_active_gi_cofold/ffar3_wt_active_gi_cofold_model.cif", "R"),
          ("inactive candidate", f"{BASE}/work/active_state/inactive_trimmed/ffar3_wt_inactive_core.cif", None)]),
    ]
    for name, ref_cif, rc, models in sets:
        print(f"===== {name} vs experimental active reference =====")
        for label, cif, mc in models:
            core, m6, x6, med6, m3, nc, n6 = run(cif, mc, ref_cif, rc)
            print(f"  {label:20s} core={core:5.2f}  TM6 mean={m6:5.2f} median={med6:5.2f} max={x6:5.2f}  TM3ctrl mean={m3:5.2f} (n={nc}/{n6})")


if __name__ == "__main__":
    main()
