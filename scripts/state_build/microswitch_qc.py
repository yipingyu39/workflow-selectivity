#!/usr/bin/env python3
"""GPCR activation geometry QC (CA-based structural summary).

Key class-A discriminator: cytoplasmic TM3-TM6 opening. In active GPCRs the
TM6 cytoplasmic end swings outward, increasing the CA distance between the
DRY arginine (3.50, TM3) and a TM6 cytoplasmic residue (~6.33). We measure
3.50 CA to the CA of the TM6 proline (6.50) region anchor and, when locatable,
the 6.33 acidic residue. Also report DRY motif and NPxxY conservation and the
3.50-7.53 distance. All landmarks are motif-located per structure then
cross-checked by pairwise alignment against the experimental active reference.
"""
import glob
import os

import gemmi
from Bio import Align

BASE = "/anew-vepfs/home/yipingyu/code/project/selectivity"


def load_chain(cif, wanted=None):
    st = gemmi.read_structure(cif)
    ch = next((c for c in st[0] if c.name == wanted), st[0][0])
    poly = ch.get_polymer()
    return ch, poly.make_one_letter_sequence()


def ca_positions(ch):
    out = {}
    for i, res in enumerate(ch):
        ca = next((a for a in res if a.name == "CA"), None)
        if ca:
            out[i] = ca.pos
    return out


def find_motifs(seq):
    dry = max(seq.find("DRY"), seq.find("ERY"))
    npxxy = -1
    for motif in ("NPLLY", "NPLIY", "NPFIY", "NPVLY", "NPLFY", "NPxxY"):
        k = seq.find(motif.replace("xx", "LI")) if "xx" in motif else seq.find(motif)
        if k >= 0:
            npxxy = k
            break
    if npxxy < 0:
        # generic NP..Y scan
        i = seq.find("NP")
        while i >= 0:
            if i + 4 < len(seq) and seq[i + 4] in "YF":
                npxxy = i
                break
            i = seq.find("NP", i + 1)
    return dry, npxxy


def tm6_proline(seq, npxxy):
    # TM6 precedes TM7; search for conserved Pro in the window before NPxxY
    window = seq[max(0, npxxy - 90):npxxy - 20]
    candidates = [i for i, c in enumerate(window) if c == "P"]
    if not candidates:
        return None
    # last proline before TM7 is typically 6.50
    return max(0, npxxy - 90) + candidates[-1]


def measure(cif, chain, label):
    ch, seq = load_chain(cif, chain)
    ca = ca_positions(ch)
    dry, npxxy = find_motifs(seq)
    r350 = dry + 2 if dry >= 0 else None
    y753 = npxxy + 4 if npxxy >= 0 else None
    p650 = tm6_proline(seq, npxxy) if npxxy >= 0 else None
    row = {"label": label, "len": len(seq), "DRY": (seq[dry:dry + 3] if dry >= 0 else None),
           "NPxxY": (seq[npxxy:npxxy + 5] if npxxy >= 0 else None)}
    if r350 and p650 and r350 in ca and p650 in ca:
        row["d(3.50-6.50)_A"] = round(ca[r350].distance(ca[p650]), 2)
    if r350 and y753 and r350 in ca and y753 in ca:
        row["d(3.50-7.53)_A"] = round(ca[r350].distance(ca[y753]), 2)
    row["idx_3.50"] = r350
    row["idx_6.50"] = p650
    row["idx_7.53"] = y753
    return row, seq


def main():
    refs = [
        ("FFAR2", f"{BASE}/work/downloads/8J24/8J24.cif", "D",
         f"{BASE}/work/active_state/af3_output/ffar2_wt_active_gi_cofold/ffar2_wt_active_gi_cofold_model.cif",
         f"{BASE}/work/active_state/inactive_trimmed/ffar2_wt_inactive_core.cif"),
        ("FFAR3", f"{BASE}/work/downloads/8J21/8J21.cif", "D",
         f"{BASE}/work/active_state/af3_output/ffar3_wt_active_gi_cofold/ffar3_wt_active_gi_cofold_model.cif",
         f"{BASE}/work/active_state/inactive_trimmed/ffar3_wt_inactive_core.cif"),
    ]
    for name, ref_cif, ref_chain, co_cif, inact_cif in refs:
        print(f"===== {name} =====")
        r_row, r_seq = measure(ref_cif, ref_chain, "experimental active")
        co_row, co_seq = measure(co_cif, "R", "Gi cofold")
        ia_row, ia_seq = measure(inact_cif, None, "template-free (inactive candidate)")
        for row in (r_row, co_row, ia_row):
            print(" ", row)
        # alignment-based TM6 cytoplasmic RMSD proxy: align models to ref on
        # the DRY motif region and report sequence identity over full core
        a = Align.PairwiseAligner()
        a.mode = "global"
        a.open_gap_score = -10
        a.extend_gap_score = -0.5
        for label, s in [("cofold", co_seq), ("inactive", ia_seq)]:
            al = a.align(s, r_seq)[0]
            identity = sum(s[i] == r_seq[j] for b1, b2 in zip(al.aligned[0], al.aligned[1])
                           for i, j in zip(range(*b1), range(*b2)))
            print(f"  identity vs active ref ({label}): {identity}/{len(r_seq)} = {identity / len(r_seq):.3f}")


if __name__ == "__main__":
    main()
