#!/usr/bin/env python3
"""Repair the PDBFixer-built ECL2 loop by transplanting the AF3 loop segment.

Root cause: PDBFixer's geometric placement of the internally missing ECL2
residues (trimmed positions 141-154) produces D-amino (inverted CA) stereo-
chemistry, and OpenMM vacuum minimization flips further residues over the
chiral barrier. The AF3 model covers the full construct with correct L-amino
topology, so we reuse its ECL2 coordinates while keeping the experimental
8J24 backbone for every other residue.

Frames differ, so the AF3 chain is first Kabsch-aligned to the state model on
the conserved (non-ECL2) CA set. Only heavy atoms are written; gmxbuilder
re-protonates at pH 7 in its structure step.

Numbering: trimmed state model resid N == AF3 full-length resid N+8
(supplied construct is full-length positions 9-274).

Outputs a heavy-atom repaired PDB; does NOT overwrite state_model.pdb.
Run with the gmxbuilder venv (gemmi, numpy):
  .venv/bin/python -I transplant_af3_ecl2.py <state_model.pdb> <af3_model.cif>
      <trim_lo> <trim_hi> <offset> <out.pdb>
"""
from __future__ import annotations

import sys
from pathlib import Path

import gemmi
import numpy as np


def load_residue_atoms(path: str):
    """Return {resid: {atom_name: (coord, element)}} for the first model/chain."""
    st = gemmi.read_structure(path)
    model = st[0]
    chain = list(model)[0]
    out = {}
    for res in chain:
        d = {}
        for atom in res:
            d[atom.name] = (np.array([atom.pos.x, atom.pos.y, atom.pos.z]),
                            atom.element.name.upper())
        out[res.seqid.num] = (res.name, d)
    return out


def kabsch_Rt(P: np.ndarray, Q: np.ndarray):
    """Rotation/translation mapping P onto Q (matched point rows)."""
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    t = qc - R @ pc
    return R, t


def chirality_det(atoms: dict) -> float | None:
    if not all(k in atoms for k in ("N", "CA", "C", "CB")):
        return None
    ca = atoms["CA"][0]
    return float(np.linalg.det(np.array([atoms[k][0] - ca for k in ("N", "C", "CB")])))


def main() -> int:
    state_pdb, af3_cif, lo, hi, offset, out_pdb = sys.argv[1:7]
    lo, hi, offset = int(lo), int(hi), int(offset)
    state = load_residue_atoms(state_pdb)
    af3 = load_residue_atoms(af3_cif)

    loop = set(range(lo, hi + 1))
    # Core CA correspondences excluding the transplanted loop.
    core = sorted(r for r in state if r not in loop and (r + offset) in af3)
    P = np.array([af3[r + offset][1]["CA"][0] for r in core])
    Q = np.array([state[r][1]["CA"][0] for r in core])
    R, t = kabsch_Rt(P, Q)
    aligned_rmsd = float(np.sqrt(((np.array([R @ p + t for p in P]) - Q) ** 2).sum(1).mean()))
    print(f"Kabsch core CA pairs: {len(core)}, aligned RMSD: {aligned_rmsd:.3f} A")

    # Verify every loop residue identity matches before transplanting.
    for r in sorted(loop):
        s_name = state[r][0]
        a_name = af3[r + offset][0]
        if s_name != a_name:
            raise SystemExit(f"identity mismatch at trim {r}: state {s_name} vs AF3 {a_name}")
    print("loop residue identities: all match")

    # Build a fresh heavy-atom structure: non-loop residues come straight from
    # the state model, loop residues from the aligned AF3 model. Rebuilding
    # (rather than mutating gemmi in place) avoids altloc-keyed removal quirks.
    st_in = gemmi.read_structure(state_pdb)
    src_chain = list(st_in[0])[0]
    out = gemmi.Structure()
    out.name = Path(out_pdb).stem
    model = gemmi.Model("1")
    chain = gemmi.Chain("A")
    loop_set = loop
    for sres in src_chain:
        rid = sres.seqid.num
        nr = gemmi.Residue()
        nr.name = sres.name
        nr.seqid = sres.seqid
        if rid in loop_set:
            src_atoms = af3[rid + offset][1]
            for name, (coord, element) in src_atoms.items():
                if element == "H":
                    continue
                moved = R @ coord + t
                na = gemmi.Atom()
                na.name = name
                na.element = gemmi.Element(element)
                na.pos = gemmi.Position(float(moved[0]), float(moved[1]), float(moved[2]))
                nr.add_atom(na)
        else:
            for atom in sres:
                if atom.element.name.upper() == "H":
                    continue
                na = gemmi.Atom()
                na.name = atom.name
                na.element = atom.element
                na.pos = gemmi.Position(atom.pos.x, atom.pos.y, atom.pos.z)
                nr.add_atom(na)
        chain.add_residue(nr)
    model.add_chain(chain)
    out.add_model(model)

    Path(out_pdb).parent.mkdir(parents=True, exist_ok=True)
    out.write_pdb(out_pdb)
    print(f"wrote {out_pdb}")

    # ---- hard gates: chirality over the whole repaired model ----
    repaired = load_residue_atoms(out_pdb)
    bad = []
    for rid, (rname, atoms) in sorted(repaired.items()):
        det = chirality_det(atoms)
        if det is not None and det <= 0:
            bad.append((rid, rname, round(det, 3)))
    print("D-like/degenerate residues after transplant:", bad if bad else "NONE")

    # junction bond geometry: CA-C and N-CA across the two boundaries
    for boundary in ((lo - 1, lo), (hi, hi + 1)):
        a, b = boundary
        ca_c = np.linalg.norm(repaired[a][1]["C"][0] - repaired[b][1]["N"][0])
        print(f"peptide bond {a}C - {b}N: {ca_c:.3f} A (ideal ~1.33)")
    return 0 if not bad else 2


if __name__ == "__main__":
    sys.exit(main())
