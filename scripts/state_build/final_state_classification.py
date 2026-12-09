#!/usr/bin/env python3
"""Final two-state classification of the delivered experiment-anchored models.

Dual-reference logic with the calibrated TM6 cytoplasmic-tip window
(fraction 0.745-0.80 of the reference chain):
  - each model is superposed (Kabsch on all common CA pairs) onto the
    experimental active reference (8J24-D FFAR2 / 8J21-D FFAR3) and onto
    the experimental inactive reference (8Y6Y-A FFAR2);
  - mean CA displacement inside the TM6-tip window is computed against
    each reference; the lower-distance reference decides the state call.
Frame-independent cross-check: internal R3.50 (motif arginine) to TM6-tip
CA distance, which needs no superposition.

Controls that must pass:
  8Y6Y-A vs 8J24-D  -> inactive-like (large TM6-tip separation, ~10-11 A)
  9CM7-R (active FFAR2-Gi) vs 8J24-D -> active-like (small)
Runs on state_model.pdb inputs; common-frame CIFs were verified to give
identical numbers (Kabsch removes the frame anyway).
"""
import glob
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
TIP_REFS_8J24 = range(194, 201)  # 1-based TM6 tip reference indices, 8J24 numbering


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


def tm6_tip_distance(mobile_cif, ref_cif, ref_chain=None):
    mseq, mca = chain_seq_ca(mobile_cif)
    rseq, rca = chain_seq_ca(ref_cif, ref_chain)
    pp = [(q, r) for q, r in align_pairs(mseq, rseq) if q in mca and r in rca]
    P = np.array([mca[q] for q, _ in pp])
    Q = np.array([rca[r] for _, r in pp])
    R, t = kabsch(P, Q)
    res = np.array([(r, np.linalg.norm(R @ mca[q] + t - rca[r]))
                    for q, r in pp])
    n = len(rseq)
    lo, hi = int(n * TM6_LO), int(n * TM6_HI)
    m = (res[:, 0] >= lo) & (res[:, 0] <= hi)
    core = float(np.sqrt((res[:, 1] ** 2).mean()))
    return round(float(res[m, 1].mean()), 2), round(core, 2), int(m.sum())


def internal_metric(mobile_cif, wanted_chain=None):
    """Frame-independent: R3.50 (ERY/DRY/ERF arginine) to mean TM6-tip CA.

    Tip indices are 8J24 reference positions 194-200 (1-based), mapped into
    the mobile sequence by global alignment.
    """
    mseq, mca = chain_seq_ca(mobile_cif, wanted_chain)
    ref_seq, ref_ca = chain_seq_ca(*ACTIVE_REF["FFAR2"])
    r2q = {r: q for q, r in align_pairs(mseq, ref_seq)}
    motif = max((mseq.find(x) for x in ("ERY", "DRY", "ERF") if x in mseq))
    arg = motif + 2  # arginine is motif index + 2
    tip_q = [r2q[r - 1] for r in TIP_REFS_8J24 if (r - 1) in r2q]
    tip_q = [q for q in tip_q if q in mca]
    if arg not in mca or not tip_q:
        return None
    d = float(np.mean([np.linalg.norm(mca[arg] - mca[q]) for q in tip_q]))
    return round(d, 2)


def classify(mobile_cif, receptor):
    d_act, core_act, n_act = tm6_tip_distance(mobile_cif, *ACTIVE_REF[receptor])
    d_in, core_in, n_in = tm6_tip_distance(mobile_cif, *INACTIVE_REF)
    call = "active-like" if d_act < d_in else "inactive-like"
    return {"tm6tip_vs_active_ref_A": d_act, "core_vs_active_ref_A": core_act,
            "tm6tip_window_pairs_active": n_act,
            "tm6tip_vs_inactive_ref_A": d_in, "core_vs_inactive_ref_A": core_in,
            "tm6tip_window_pairs_inactive": n_in,
            "internal_R3.50_TM6tip_A": internal_metric(mobile_cif),
            "state_call": call}


def main():
    rows = []
    for model in sorted(glob.glob(f"{BASE}/work/state_build/*/*/state_model.pdb")):
        jobdir = os.path.dirname(model)
        state, tag = jobdir.split("/")[-2:]
        receptor = "FFAR2" if tag.startswith("ffar2") else "FFAR3"
        row = {"intended_state": state, "job": tag, "receptor": receptor}
        row.update(classify(model, receptor))
        rows.append(row)
        print(f"{state:9s} {tag:28s} act={row['tm6tip_vs_active_ref_A']:6.2f} "
              f"inact={row['tm6tip_vs_inactive_ref_A']:6.2f} "
              f"internal={row['internal_R3.50_TM6tip_A']:6.2f} -> {row['state_call']}")

    controls = []
    d, core, n = tm6_tip_distance(INACTIVE_REF[0], *ACTIVE_REF["FFAR2"])
    controls.append({"control": "8Y6Y-A (inactive FFAR2) vs 8J24-D",
                     "tm6tip_A": d, "core_A": core, "pairs": n,
                     "internal_R3.50_TM6tip_A": internal_metric(INACTIVE_REF[0], "A"),
                     "expect": "inactive-like: large TM6-tip separation, short internal R-TM6"})
    d, core, n = tm6_tip_distance(f"{BASE}/work/active_state/rcsb/9CM7.cif",
                                  *ACTIVE_REF["FFAR2"])
    controls.append({"control": "9CM7-R (active FFAR2-Gi) vs 8J24-D",
                     "tm6tip_A": d, "core_A": core, "pairs": n,
                     "internal_R3.50_TM6tip_A": internal_metric(
                         f"{BASE}/work/active_state/rcsb/9CM7.cif", "R"),
                     "expect": "active-like: small TM6-tip separation, long internal R-TM6"})
    # Cross-receptor external RMSD is unreliable (global alignment drifts in
    # the TM6 window); use the frame-independent internal metric instead.
    for label, cif, ch in [("8J24-D active FFAR2", ACTIVE_REF["FFAR2"][0], "D"),
                           ("8J21-D active FFAR3", ACTIVE_REF["FFAR3"][0], "D"),
                           ("8Y6Y-A inactive FFAR2", INACTIVE_REF[0], "A")]:
        controls.append({"control": f"internal metric anchor: {label}",
                         "internal_R3.50_TM6tip_A": internal_metric(cif, ch),
                         "expect": "active anchors ~17.5-18 A; inactive anchor ~16 A"})
    for c in controls:
        print("CTRL", c["control"],
              "tm6tip=", c.get("tm6tip_A", "-"),
              "internal=", c.get("internal_R3.50_TM6tip_A", "-"),
              "|", c["expect"])

    intended_match = sum(
        r["state_call"].startswith(r["intended_state"]) for r in rows)
    out = {"window": [TM6_LO, TM6_HI],
           "rule": "lower TM6-tip mean CA displacement decides state",
           "models": rows, "controls": controls,
           "intended_state_match": f"{intended_match}/{len(rows)}"}
    out_path = f"{BASE}/work/active_state/qc/final_state_classification.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote", out_path, "| intended-state match:", out["intended_state_match"])


if __name__ == "__main__":
    main()
