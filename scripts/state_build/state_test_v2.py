#!/usr/bin/env python3
"""State discrimination v2.

The v1 fractional window 0.58-0.70 landed on the rigid helix bundle core and
could not separate active from inactive (active-vs-active residuals there are
~1.4 A, inactive-vs-active ~1.2 A). Calibration against the experimental
inactive FFAR2 structure 8Y6Y (GLPG0974 antagonist, no G protein) vs the
active Gi complex 8J24 chain D locates the real activation ridge at reference
fraction ~0.745-0.80: the TM6 cytoplasmic tip, with CA residuals of 4-11 A
between the two experimental states.

Each model is superposed (numpy Kabsch on all aligned core CA pairs) onto BOTH
the experimental active reference and (FFAR2) the experimental inactive
reference. State is called by which reference the TM6-tip window is closer to.
"""
import glob
import json
import os

import gemmi
import numpy as np
from Bio import Align

BASE = "/anew-vepfs/home/yipingyu/code/project/selectivity"

# (active ref cif, chain), inactive ref only exists for FFAR2.
REFS = {
    "FFAR2": {
        "active": (f"{BASE}/work/downloads/8J24/8J24.cif", "D"),
        "inactive": (f"{BASE}/work/active_state/rcsb/inactive_candidates/8Y6Y.cif", "A"),
    },
    "FFAR3": {
        "active": (f"{BASE}/work/downloads/8J21/8J21.cif", "D"),
    },
}
# TM6 cytoplasmic-tip window as fraction of reference chain length, calibrated
# on 8Y6Y vs 8J24 (ridge at frac 0.745-0.80).
TM6_LO, TM6_HI = 0.745, 0.80
TM3_LO, TM3_HI = 0.30, 0.38  # rigid core control


def chain(cif, wanted):
    st = gemmi.read_structure(cif)
    return next((c for c in st[0] if c.name == wanted), st[0][0])


def coords(ch):
    return {i: np.array([a.pos.x, a.pos.y, a.pos.z]) for i, r in enumerate(ch)
            for a in r if a.name == "CA"}


def index_pairs(qseq, rseq):
    a = Align.PairwiseAligner()
    a.mode = "global"
    a.open_gap_score = -10
    a.extend_gap_score = -0.5
    al = a.align(qseq, rseq)[0].aligned
    return [x for b in zip(al[0], al[1]) for x in zip(range(*b[0]), range(*b[1]))]


def kabsch(P, Q):
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, qc - R @ pc


def displacements(mobile_cif, mobile_chain, ref_cif, ref_chain):
    mch, rch = chain(mobile_cif, mobile_chain), chain(ref_cif, ref_chain)
    mseq = mch.get_polymer().make_one_letter_sequence()
    rseq = rch.get_polymer().make_one_letter_sequence()
    mco, rco = coords(mch), coords(rch)
    pp = [(q, r) for q, r in index_pairs(mseq, rseq) if q in mco and r in rco]
    P = np.array([mco[q] for q, _ in pp])
    Q = np.array([rco[r] for _, r in pp])
    R, t = kabsch(P, Q)
    res = np.array([(r, np.linalg.norm(R @ mco[q] + t - rco[r])) for q, r in pp])
    n = len(rseq)

    def window(lo, hi):
        m = (res[:, 0] >= int(n * lo)) & (res[:, 0] <= int(n * hi))
        return float(res[m, 1].mean()), float(res[m, 1].max()), int(m.sum())

    full = float(np.sqrt((res[:, 1] ** 2).mean()))
    tm6 = window(TM6_LO, TM6_HI)
    tm3 = window(TM3_LO, TM3_HI)
    return {"full_core_rmsd": round(full, 2),
            "tm6_tip_mean": round(tm6[0], 2), "tm6_tip_max": round(tm6[1], 2),
            "tm6_n": tm6[2], "tm3_core_mean": round(tm3[0], 2)}


def main():
    rows = []
    jobs = {
        "FFAR2": [
            ("exp_inactive_8Y6Y", f"{BASE}/work/active_state/rcsb/inactive_candidates/8Y6Y.cif", "A"),
            ("exp_active_9CM7", f"{BASE}/work/active_state/rcsb/9CM7.cif", "R"),
        ] + [
            (os.path.basename(d.rstrip("/")).replace("_active_templated", "_templated"),
             glob.glob(d + "*_model.cif")[0], "R")
            for d in sorted(glob.glob(f"{BASE}/work/active_state/af3_output_templated/ffar2_*/"))
        ] + [
            ("cofold_ffar2_wt",
             f"{BASE}/work/active_state/af3_output/ffar2_wt_active_gi_cofold/ffar2_wt_active_gi_cofold_model.cif", "R"),
            *[("notemplate_" + os.path.basename(p).replace("_inactive_core.cif", ""),
               p, None)
              for p in sorted(glob.glob(f"{BASE}/work/active_state/inactive_trimmed/ffar2_*_inactive_core.cif"))],
        ],
        "FFAR3": [
            (os.path.basename(d.rstrip("/")).replace("_active_templated", "_templated"),
             glob.glob(d + "*_model.cif")[0], "R")
            for d in sorted(glob.glob(f"{BASE}/work/active_state/af3_output_templated/ffar3_*/"))
        ] + [
            ("cofold_ffar3_wt",
             f"{BASE}/work/active_state/af3_output/ffar3_wt_active_gi_cofold/ffar3_wt_active_gi_cofold_model.cif", "R"),
            *[("notemplate_" + os.path.basename(p).replace("_inactive_core.cif", ""),
               p, None)
              for p in sorted(glob.glob(f"{BASE}/work/active_state/inactive_trimmed/ffar3_*_inactive_core.cif"))],
        ],
    }
    for receptor, cases in jobs.items():
        print(f"===== {receptor} (TM6 tip window frac {TM6_LO}-{TM6_HI}) =====")
        for label, cif, mc in cases:
            if not os.path.exists(cif):
                print(f"  {label:34s} MISSING {cif}")
                continue
            entry = {"receptor": receptor, "model": label}
            for state, (rcif, rw) in REFS[receptor].items():
                m = displacements(cif, mc, rcif, rw)
                entry[f"vs_{state}"] = m
            if "vs_inactive" in entry and "vs_active" in entry:
                da = entry["vs_active"]["tm6_tip_mean"]
                di = entry["vs_inactive"]["tm6_tip_mean"]
                entry["tm6_state_call"] = "active-like" if da < di else "inactive-like"
                entry["tm6_margin_A"] = round(di - da, 2)
            rows.append(entry)
            a = entry["vs_active"]
            extra = ""
            if "vs_inactive" in entry:
                i = entry["vs_inactive"]
                extra = (f" | vs_inactive tm6={i['tm6_tip_mean']:5.2f} "
                         f"-> {entry['tm6_state_call']} (margin {entry['tm6_margin_A']:+.2f})")
            print(f"  {label:34s} vs_active: core={a['full_core_rmsd']:5.2f} "
                  f"tm6tip={a['tm6_tip_mean']:5.2f}/{a['tm6_tip_max']:5.2f} "
                  f"tm3={a['tm3_core_mean']:4.2f}{extra}")
    out = f"{BASE}/work/active_state/qc/state_discrimination_v2.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        json.dump({"window_fraction": [TM6_LO, TM6_HI],
                   "calibration": "8Y6Y(exp inactive FFAR2) vs 8J24-D(exp active): "
                                  "TM6 tip ridge 4-11 A; helix core <1.5 A",
                   "rows": rows}, fh, indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()
