#!/usr/bin/env python3
"""TM6 two-state classification for the 2-chain FFAR2 + mini-Gs AF3 output.

Reuses the calibrated primitives from final_state_classification.py but forces
the receptor chain R: the mini-Gs cofold CIF orders chains G then R, while the
shared classifier defaults to the first chain (which would wrongly pick mini-Gs).

Calibration (window fraction 0.745-0.80, Kabsch on all common CA pairs):
  active reference   = 8J24-D (exp active FFAR2-Gi)
  inactive reference = 8Y6Y-A (exp inactive FFAR2)
  rule: lower TM6-tip mean CA displacement decides the state.
Frame-independent cross-check: internal R3.50 (ERY arginine) to TM6-tip CA.
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from final_state_classification import (  # noqa: E402
    ACTIVE_REF,
    INACTIVE_REF,
    TIP_REFS_8J24,
    TM6_HI,
    TM6_LO,
    align_pairs,
    chain_seq_ca,
    kabsch,
)

BASE = "/anew-vepfs/home/yipingyu/code/project/selectivity"
OUT = f"{BASE}/work/active_state/af3_output_minigs/ffar2_wt_active_minigs_cofold"
RECEPTOR_CHAIN = "R"


def tm6_tip_on_chain(mobile_cif, chain, ref_cif, ref_chain):
    mseq, mca = chain_seq_ca(mobile_cif, chain)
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


def internal_on_chain(mobile_cif, chain):
    mseq, mca = chain_seq_ca(mobile_cif, chain)
    ref_seq, _ = chain_seq_ca(*ACTIVE_REF["FFAR2"])
    r2q = {r: q for q, r in align_pairs(mseq, ref_seq)}
    motif = max((mseq.find(x) for x in ("ERY", "DRY", "ERF") if x in mseq))
    arg = motif + 2
    tip_q = [r2q[r - 1] for r in TIP_REFS_8J24 if (r - 1) in r2q]
    tip_q = [q for q in tip_q if q in mca]
    if arg not in mca or not tip_q:
        return None
    return round(float(np.mean([np.linalg.norm(mca[arg] - mca[q]) for q in tip_q])), 2)


def classify_receptor(cif):
    d_act, core_act, n_act = tm6_tip_on_chain(cif, RECEPTOR_CHAIN, *ACTIVE_REF["FFAR2"])
    d_in, core_in, n_in = tm6_tip_on_chain(cif, RECEPTOR_CHAIN, *INACTIVE_REF)
    return {
        "tm6tip_vs_active_ref_A": d_act,
        "core_vs_active_ref_A": core_act,
        "tm6tip_window_pairs_active": n_act,
        "tm6tip_vs_inactive_ref_A": d_in,
        "core_vs_inactive_ref_A": core_in,
        "tm6tip_window_pairs_inactive": n_in,
        "internal_R3.50_TM6tip_A": internal_on_chain(cif, RECEPTOR_CHAIN),
        "state_call": "active-like" if d_act < d_in else "inactive-like",
        "tm6_margin_A": round(d_in - d_act, 2),
    }


def main():
    cifs = sorted(glob.glob(f"{OUT}/seed-1_sample-*/model.cif"))
    rows = []
    print("=== mini-Gs cofold: receptor chain R TM6 classification ===")
    for cif in cifs:
        sample = cif.split("/")[-2]
        row = {"sample": sample}
        row.update(classify_receptor(cif))
        rows.append(row)
        print(f"{sample:14s} act={row['tm6tip_vs_active_ref_A']:6.2f} "
              f"inact={row['tm6tip_vs_inactive_ref_A']:6.2f} "
              f"core_act={row['core_vs_active_ref_A']:5.2f} "
              f"internal={row['internal_R3.50_TM6tip_A']:6.2f} "
              f"margin={row['tm6_margin_A']:6.2f} -> {row['state_call']}")

    # Controls on the same primitives/chains.
    controls = []
    d, c, n = tm6_tip_on_chain(INACTIVE_REF[0], "A", *ACTIVE_REF["FFAR2"])
    controls.append({"control": "8Y6Y-A inactive vs 8J24-D", "tm6tip_A": d,
                     "core_A": c, "internal_A": internal_on_chain(INACTIVE_REF[0], "A")})
    d, c, n = tm6_tip_on_chain(f"{BASE}/work/active_state/rcsb/9CM7.cif", "R", *ACTIVE_REF["FFAR2"])
    controls.append({"control": "9CM7-R active vs 8J24-D", "tm6tip_A": d,
                     "core_A": c, "internal_A": internal_on_chain(
                         f"{BASE}/work/active_state/rcsb/9CM7.cif", "R")})
    print("\n=== controls ===")
    for ctl in controls:
        print(f"{ctl['control']:32s} tm6tip={ctl['tm6tip_A']:6.2f} "
              f"core={ctl['core_A']:5.2f} internal={ctl['internal_A']:6.2f}")

    active_n = sum(r["state_call"] == "active-like" for r in rows)
    out = {
        "window_fraction": [TM6_LO, TM6_HI],
        "rule": "lower receptor TM6-tip mean CA displacement decides state; chain R forced",
        "active_ref": "8J24-D", "inactive_ref": "8Y6Y-A",
        "samples": rows,
        "controls": controls,
        "active_like_fraction": f"{active_n}/{len(rows)}",
    }
    outp = f"{BASE}/work/active_state/qc/minigs_cofold_tm6_classification.json"
    os.makedirs(os.path.dirname(outp), exist_ok=True)
    with open(outp, "w") as fh:
        json.dump(out, fh, indent=2)
    print("\nwrote", outp, "| active-like:", out["active_like_fraction"])


if __name__ == "__main__":
    main()
