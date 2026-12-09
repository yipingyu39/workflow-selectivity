#!/usr/bin/env python3
"""Define matched N/C trim boundaries for FFAR2 and FFAR3 supplied backgrounds.

Evidence combined:
1. Pairwise alignment of supplied FFAR2 (311 aa) vs FFAR3 (314 aa).
2. Experimentally resolved receptor spans in 8J24 (FFAR2) / 8J21 (FFAR3),
   mapped onto supplied sequence indices.
3. Per-residue pLDDT (CIF B-factor) of the existing template-free AF3 models.
"""
import json

import gemmi
from Bio import Align

BASE = "/anew-vepfs/home/yipingyu/code/project/selectivity"


def fasta(path):
    return "".join(l.strip() for l in open(path) if not l.startswith(">"))


def exp_span(cif, chain, supplied):
    st = gemmi.read_structure(cif)
    seq = st[0][chain].get_polymer().make_one_letter_sequence().replace("-", "")
    n = supplied.find(seq[:20])
    c = supplied.find(seq[-20:]) + 20
    return n + 1, c, seq  # 1-based inclusive-ish: start residue, end exclusive index+1


def per_residue_plddt(cif):
    st = gemmi.read_structure(cif)
    out = []
    for ch in st[0]:
        poly = ch.get_polymer()
        if poly.length() < 100:
            continue
        for res in poly:
            atoms = [a for a in res if a.element.name == "C"]
            if atoms:
                out.append((res.seqid.num, sum(a.b_iso for a in atoms) / len(atoms)))
    return out


f2 = fasta(f"{BASE}/work/inputs/FFAR2_WT.fasta")
f3 = fasta(f"{BASE}/work/inputs/FFAR3_WT.fasta")
print(f"supplied lengths: FFAR2={len(f2)} FFAR3={len(f3)}")

n2, c2, s2 = exp_span(f"{BASE}/work/downloads/8J24/8J24.cif", "D", f2)
n3, c3, s3 = exp_span(f"{BASE}/work/downloads/8J21/8J21.cif", "D", f3)
print(f"experimental resolved spans (supplied numbering): FFAR2 {n2}..{c2 - 1}  FFAR3 {n3}..{c3 - 1}")

aligner = Align.PairwiseAligner()
aligner.mode = "global"
aligner.open_gap_score = -10
aligner.extend_gap_score = -0.5
al = aligner.align(f2, f3)[0]
aligned = al.aligned
# blocks: list of (start0,end0),(start1,end1) 0-based half-open
blocks2, blocks3 = aligned
print("alignment blocks (0-based half-open):")
for b2, b3 in zip(blocks2, blocks3):
    print(f"  FFAR2 {b2[0] + 1:3d}-{b2[1]:3d}  FFAR3 {b3[0] + 1:3d}-{b3[1]:3d}")

# map supplied index -> homolog index via blocks
map23 = {}
for (a0, a1), (b0, b1) in zip(blocks2, blocks3):
    for x, y in zip(range(a0, a1), range(b0, b1)):
        map23[x] = y

# what FFAR3 positions correspond to the FFAR2 experimental boundaries and vice versa
print("FFAR2 exp N residue", n2, "-> FFAR3", map23.get(n2 - 1, "gap") + 1 if map23.get(n2 - 1) is not None else "gap")
print("FFAR2 exp C residue", c2 - 1, "-> FFAR3", (map23.get(c2 - 2, -1) + 1) if c2 - 2 in map23 else "gap")
print("FFAR3 exp N residue", n3, "-> FFAR2", next((k + 1 for k, v in map23.items() if v == n3 - 1), "gap"))
print("FFAR3 exp C residue", c3 - 1, "-> FFAR2", next((k + 1 for k, v in map23.items() if v == c3 - 2), "gap"))

# pLDDT profile of existing AF3 models
for name, cif in [
    ("FFAR2", f"{BASE}/work/af3_output/ffar2_wt/ffar2_wt_model.cif"),
    ("FFAR3", f"{BASE}/work/af3_output/ffar3_wt/ffar3_wt_model.cif"),
]:
    prof = per_residue_plddt(cif)
    vals = [v for _, v in prof]
    tails = [(20, "1-20"), (40, "1-40")]
    print(f"\n{name} AF3 pLDDT: n={len(vals)} mean={sum(vals) / len(vals):.1f}")
    for k, label in tails:
        head = vals[:k]
        print(f"  N {label}: mean={sum(head) / len(head):.1f} min={min(head):.1f}")
    for k in (20, 40):
        tail = vals[-k:]
        print(f"  C last-{k}: mean={sum(tail) / len(tail):.1f} min={min(tail):.1f}")
    # contiguous low-confidence runs (<70) at each end
    low = [i + 1 for i, v in enumerate(vals) if v < 70]
    if low:
        head_run = [r for r in low if r <= 60]
        tail_run = [r for r in low if r > len(vals) - 60]
        print("  low(<70) in first 60:", head_run)
        print("  low(<70) in last 60:", tail_run)
    json.dump(prof, open(f"{BASE}/work/active_state/trim_analysis/{name}_plddt.json", "w"))
