#!/usr/bin/env python3
"""Classify FFAR2 basin-screen trajectory frames against active/inactive references."""
import argparse
import json
from pathlib import Path

import MDAnalysis as mda
from MDAnalysis.transformations import unwrap
import numpy as np
from Bio import Align

TM6_LO, TM6_HI = 0.745, 0.80
TIP_REFS = range(194, 201)  # 1-based positions in the active-reference sequence


def sequence_and_ca(atoms):
    residues = []
    seen = set()
    for atom in atoms.select_atoms("name CA"):
        key = (atom.segid, atom.resid)
        if key not in seen:
            residues.append(atom.residue)
            seen.add(key)
    seq = "".join(res.resname for res in residues)
    # The reference PDBs have standard three-letter protein residue names.
    one = {"ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E","GLY":"G","HIS":"H","ILE":"I","LEU":"L","LYS":"K","MET":"M","PHE":"F","PRO":"P","SER":"S","THR":"T","TRP":"W","TYR":"Y","VAL":"V"}
    return "".join(one.get(res.resname, "X") for res in residues), residues


def aligned_pairs(mobile, reference):
    aligner = Align.PairwiseAligner()
    aligner.mode = "global"
    aligner.open_gap_score = -10
    aligner.extend_gap_score = -0.5
    blocks = aligner.align(mobile, reference)[0].aligned
    return [pair for left, right in zip(blocks[0], blocks[1])
            for pair in zip(range(*left), range(*right))]


def kabsch(mobile, reference):
    mc, rc = mobile.mean(axis=0), reference.mean(axis=0)
    u, _, vt = np.linalg.svd((mobile - mc).T @ (reference - rc))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rotation = vt.T @ np.diag([1, 1, d]) @ u.T
    return rotation, rc - rotation @ mc


def load_reference(path):
    universe = mda.Universe(str(path))
    seq, residues = sequence_and_ca(universe.atoms)
    coords = np.array([res.atoms.select_atoms("name CA").positions[0] for res in residues])
    return seq, coords


def reference_mapping(mobile_seq, ref_seq, ref_coords):
    pairs = aligned_pairs(mobile_seq, ref_seq)
    lo, hi = int(len(ref_seq) * TM6_LO), int(len(ref_seq) * TM6_HI)
    core = [(m, r) for m, r in pairs if not lo <= r <= hi]
    tip = [(m, r) for m, r in pairs if lo <= r <= hi]
    return core, tip, ref_coords


def analyze(run_dir, active_ref, inactive_ref):
    run_dir = Path(run_dir)
    universe = mda.Universe(str(run_dir / "basin_screen.tpr"), str(run_dir / "basin_screen.xtc"))
    protein = universe.select_atoms("protein")
    # XTC coordinates are periodic. Reconstruct bonded receptor coordinates before
    # fitting, otherwise an arbitrary box-face split corrupts TM3--TM6 geometry.
    universe.trajectory.add_transformations(unwrap(protein))
    sequence, residues = sequence_and_ca(protein)
    ca = np.array([res.atoms.select_atoms("name CA").indices[0] for res in residues])
    act_seq, act_xyz = load_reference(active_ref)
    ina_seq, ina_xyz = load_reference(inactive_ref)
    maps = {"active": reference_mapping(sequence, act_seq, act_xyz),
            "inactive": reference_mapping(sequence, ina_seq, ina_xyz)}
    motif = max(sequence.find(x) for x in ("ERY", "DRY", "ERF"))
    if motif < 0:
        raise ValueError("Could not locate ERY/DRY/ERF motif in simulated receptor")
    r350 = motif + 2
    active_ref_to_mobile = {r: m for m, r in aligned_pairs(sequence, act_seq)}
    tip_mobile = [active_ref_to_mobile[r - 1] for r in TIP_REFS if r - 1 in active_ref_to_mobile]
    rows = []
    for ts in universe.trajectory:
        positions = universe.atoms.positions[ca].copy()  # MDAnalysis presents GROMACS coordinates in Å
        values = {"time_ns": float(ts.time / 1000.0)}
        for label, (core, tip, ref_xyz) in maps.items():
            mc = np.array([positions[m] for m, _ in core])
            rc = np.array([ref_xyz[r] for _, r in core])
            rotation, translation = kabsch(mc, rc)
            values[f"tm6tip_vs_{label}_A"] = float(np.mean([
                np.linalg.norm(rotation @ positions[m] + translation - ref_xyz[r])
                for m, r in tip]))
        values["tm6_margin_A"] = values["tm6tip_vs_inactive_A"] - values["tm6tip_vs_active_A"]
        values["state_call"] = "active-like" if values["tm6_margin_A"] > 0 else "inactive-like"
        values["internal_R3.50_TM6tip_A"] = float(np.mean([
            np.linalg.norm(positions[r350] - positions[t]) for t in tip_mobile]))
        rows.append(values)
    return rows, {"n_frames": len(rows), "sequence_length": len(sequence),
                  "core_pairs_active": len(maps["active"][0]), "tip_pairs_active": len(maps["active"][1]),
                  "core_pairs_inactive": len(maps["inactive"][0]), "tip_pairs_inactive": len(maps["inactive"][1])}


def summarize(rows, intended):
    margin = np.array([r["tm6_margin_A"] for r in rows])
    internal = np.array([r["internal_R3.50_TM6tip_A"] for r in rows])
    calls = [r["state_call"] for r in rows]
    return {"intended_label": intended, "state_call_rule": "active-like if TM6-tip is closer to active than inactive reference",
            "active_like_fraction": float(calls.count("active-like") / len(calls)),
            "inactive_like_fraction": float(calls.count("inactive-like") / len(calls)),
            "tm6_margin_A_mean": float(margin.mean()), "tm6_margin_A_sd": float(margin.std()),
            "tm6_margin_A_min": float(margin.min()), "tm6_margin_A_max": float(margin.max()),
            "internal_R3.50_TM6tip_A_mean": float(internal.mean()), "internal_R3.50_TM6tip_A_sd": float(internal.std())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--label", required=True)
    parser.add_argument("--active-ref", type=Path, required=True)
    parser.add_argument("--inactive-ref", type=Path, required=True)
    args = parser.parse_args()
    rows, mapping = analyze(args.run_dir, args.active_ref, args.inactive_ref)
    report = {"trajectory": str(args.run_dir / "basin_screen.xtc"), "mapping": mapping,
              "summary": summarize(rows, args.label), "frames": rows,
              "interpretation": "This is endpoint basin classification, not a free-energy estimate or lambda-schedule result."}
    (args.run_dir / "basin_state_analysis.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
