#!/usr/bin/env python3
"""Frame-independent activation metric v3.

Internal CA distances from the 3.50 arginine (ERY/ERF motif) to TM6
cytoplasmic-tip residues, evaluated in each structure's own coordinates via
alignment mapping onto the experimental reference indices. Calibration:

  8J24-D (active Gi):  d(R3.50, ref196) ~19.6 A, mean(194-200) ~17 A
  9CM7-R (active Gi):  ~14.7 A, mean ~16 A
  8Y6Y-A (inactive):   ~9.4 A,  mean ~8.5 A

No superposition is involved, so construct/frame differences cannot confound
the call. TM6 tip reference indices 194-200 correspond to the cytoplasmic end
of TM6 (sequence ...QPHVGAQRR... after the CWXP motif), verified in the
model-vs-8J24 alignment (one ICL3 indel at ref 134-147, no gaps in TM6).
"""
import glob
import json
import os

import gemmi
import numpy as np
from Bio import Align

BASE = "/anew-vepfs/home/yipingyu/code/project/selectivity"
TIP_REFS = list(range(194, 201))  # TM6 cytoplasmic tip, 8J24 reference indices


def load(cif, wanted):
    st = gemmi.read_structure(cif)
    ch = next((c for c in st[0] if c.name == wanted), st[0][0])
    seq = ch.get_polymer().make_one_letter_sequence()
    ca = {i: np.array([a.pos.x, a.pos.y, a.pos.z])
          for i, r in enumerate(ch) for a in r if a.name == "CA"}
    return seq, ca


def align_map(query, ref):
    a = Align.PairwiseAligner()
    a.mode = "global"
    a.open_gap_score = -10
    a.extend_gap_score = -0.5
    al = a.align(query, ref)[0].aligned
    return {q: r for (q0, q1), (r0, r1) in zip(al[0], al[1])
            for q, r in zip(range(q0, q1), range(r0, r1))}


def internal_metric(cif, chain_id, ref_seq, motif=("ERY", "DRY", "ERF")):
    seq, ca = load(cif, chain_id)
    q2r = align_map(seq, ref_seq)
    r2q = {v: k for k, v in q2r.items()}
    m = max(seq.find(x) for x in motif)
    if m < 0:
        raise ValueError(f"no 3.50 motif in {cif}")
    r350 = m + 1  # central arginine in ERY/DRY/ERF; corrected 2026-11-30
    vals = {}
    for rr in TIP_REFS:
        q = r2q.get(rr)
        if q is not None and q in ca and r350 in ca:
            vals[rr] = float(np.linalg.norm(ca[q] - ca[r350]))
    return {"motif": seq[m:m + 3], "r350_idx": r350,
            "tip_distances": {str(k): round(v, 2) for k, v in vals.items()},
            "tip_mean": round(float(np.mean(list(vals.values()))), 2),
            "tip_n": len(vals)}


def main():
    ref2_seq, _ = load(f"{BASE}/work/downloads/8J24/8J24.cif", "D")
    ref3_seq, _ = load(f"{BASE}/work/downloads/8J21/8J21.cif", "D")
    sets = {
        "FFAR2": (ref2_seq, [
            ("EXP active 8J24-D", f"{BASE}/work/downloads/8J24/8J24.cif", "D"),
            ("EXP active 9CM7-R", f"{BASE}/work/active_state/rcsb/9CM7.cif", "R"),
            ("EXP inactive 8Y6Y-A", f"{BASE}/work/active_state/rcsb/inactive_candidates/8Y6Y.cif", "A"),
            *[(os.path.basename(d.rstrip("/")).replace("_active_templated", "_TPL"),
               glob.glob(d + "*_model.cif")[0], "R")
              for d in sorted(glob.glob(f"{BASE}/work/active_state/af3_output_templated/ffar2_*/"))],
            ("cofold_wt", f"{BASE}/work/active_state/af3_output/ffar2_wt_active_gi_cofold/ffar2_wt_active_gi_cofold_model.cif", "R"),
            ("no_template_wt", f"{BASE}/work/active_state/inactive_trimmed/ffar2_wt_inactive_core.cif", None),
        ]),
        "FFAR3": (ref3_seq, [
            ("EXP active 8J21-D", f"{BASE}/work/downloads/8J21/8J21.cif", "D"),
            *[(os.path.basename(d.rstrip("/")).replace("_active_templated", "_TPL"),
               glob.glob(d + "*_model.cif")[0], "R")
              for d in sorted(glob.glob(f"{BASE}/work/active_state/af3_output_templated/ffar3_*/"))],
            ("cofold_wt", f"{BASE}/work/active_state/af3_output/ffar3_wt_active_gi_cofold/ffar3_wt_active_gi_cofold_model.cif", "R"),
            ("no_template_wt", f"{BASE}/work/active_state/inactive_trimmed/ffar3_wt_inactive_core.cif", None),
        ]),
    }
    report = {}
    for receptor, (ref_seq, cases) in sets.items():
        print(f"===== {receptor}: d(R3.50, TM6 tip mean over ref {TIP_REFS[0]}-{TIP_REFS[-1]}) =====")
        report[receptor] = []
        for label, cif, w in cases:
            if not os.path.exists(cif):
                print(f"  {label:28s} MISSING")
                continue
            r = internal_metric(cif, w, ref_seq)
            r["model"] = label
            report[receptor].append(r)
            print(f"  {label:28s} {r['motif']} mean={r['tip_mean']:6.2f} A "
                  f"(n={r['tip_n']})  {r['tip_distances']}")
    out = f"{BASE}/work/active_state/qc/internal_tm6_metric_v3.json"
    with open(out, "w") as fh:
        json.dump({"tip_ref_indices_8J24_numbering": TIP_REFS, "report": report},
                  fh, indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()
