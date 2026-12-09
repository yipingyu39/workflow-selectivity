#!/usr/bin/env python3
"""Diagnostic: check CA chirality of PDBFixer-inserted residues BEFORE any
OpenMM minimization, to localize where the D-amino inversion originates.

Replays only the PDBFixer placement part of run_pdbfixer_build.py and writes
the pre-minimization structure. Run with the relax env:
  relax/bin/python -I diagnose_loop_chirality.py <instructions.json>
"""
import json
import sys
from pathlib import Path

import numpy as np
from pdbfixer import PDBFixer

inst = json.loads(Path(sys.argv[1]).read_text())
jobdir = Path(sys.argv[1]).parent

fixer = PDBFixer(filename=inst["backbone_pdb"])
fixer.removeHeterogens(keepWater=False)
mut_strings = [f"{old3}-{resseq}-{new3}" for resseq, old3, new3, *_ in inst["mutations"]]
if mut_strings:
    fixer.applyMutations(mut_strings, "A")
fixer.missingResidues = {}
for ins in inst["insertions"]:
    key = (ins["anchor_chain_index"], ins["anchor_residue_index"])
    fixer.missingResidues.setdefault(key, []).extend(ins["sequence"])
fixer.findMissingAtoms()
fixer.addMissingAtoms()
fixer.addMissingHydrogens(7.4)

top = fixer.topology
pos = fixer.positions

# Renumber like the real pipeline so resid == target position
for i, residue in enumerate(top.residues()):
    residue.id = str(i + 1)
    residue.insertionCode = ""

out = jobdir / "diagnostic_pre_minimization.pdb"
with open(out, "w") as fh:
    from openmm import app
    app.PDBFile.writeFile(top, pos, fh, keepIds=True)

# Compute CA chirality determinant (N,C,CB about CA); L-amino => positive.
res_atoms = {}
for res in top.residues():
    rid = int(res.id)
    for atom in res.atoms():
        if atom.name in ("N", "CA", "C", "CB"):
            p = pos[atom.index]
            res_atoms.setdefault((rid, res.name), {})[atom.name] = np.array([p.x, p.y, p.z])

inserted = set()
for ins in inst["insertions"]:
    lo, hi = ins["target_positions_1based"]
    inserted.update(range(lo, hi + 1))

print(f"{'res':>4} {'resn':>4} {'insert':>7} {'det(nm^3)':>11}  verdict")
n_bad_inserted = n_bad_other = 0
for (rid, rname), a in sorted(res_atoms.items()):
    if "CB" not in a or not all(k in a for k in ("N", "CA", "C")):
        continue
    det = float(np.linalg.det(np.array([a[k] - a["CA"] for k in ("N", "C", "CB")])))
    tag = "INSERT" if rid in inserted else ""
    if det <= 0:
        verdict = "D-like"
        if rid in inserted:
            n_bad_inserted += 1
        else:
            n_bad_other += 1
    else:
        verdict = "L"
    if rid in inserted or det <= 0:
        print(f"{rid:>4} {rname:>4} {tag:>7} {det:>11.5f}  {verdict}")
print(f"\nD-like inserted residues: {n_bad_inserted}; D-like non-inserted: {n_bad_other}")
print(f"pre-minimization structure: {out}")
