#!/usr/bin/env python3
"""Stage B: PDBFixer mutation/missing-residue build + restrained OpenMM
minimization on an experimental backbone.

Run with the relax conda env (PDBFixer 1.9, OpenMM 8.1.2):
  /anew-vepfs/home/yipingyu/code/software/relax/bin/python -I \
      work/active_state/scripts/run_pdbfixer_build.py <instructions.json>

Order matters: applyMutations first (keys use original resSeq), then missing
residue insertion (keys use pre-insertion chain indices), then missing atoms,
hydrogens at pH 7.4, then CHARMM36 vacuum minimization with backbone heavy
atoms restrained so the experimental state geometry (open/closed TM6) is
retained.
"""
import json
import sys
from pathlib import Path

import numpy as np
from pdbfixer import PDBFixer
from openmm import app, unit, OpenMMException, Vec3
import openmm as mm

inst_path = Path(sys.argv[1])
inst = json.loads(inst_path.read_text())
jobdir = inst_path.parent

fixer = PDBFixer(filename=inst["backbone_pdb"])
fixer.removeHeterogens(keepWater=False)

# 1. point mutations, strings "OLD-RESSEQ-NEW" on chain A
mut_strings = [f"{old3}-{resseq}-{new3}" for resseq, old3, new3, *_ in inst["mutations"]]
if mut_strings:
    fixer.applyMutations(mut_strings, "A")

# 2. internal missing residues (e.g. ICL3), manually keyed. In PDBFixer 1.9
# addMissingAtoms() consumes missingResidues alongside missing atoms.
fixer.missingResidues = {}
for ins in inst["insertions"]:
    key = (ins["anchor_chain_index"], ins["anchor_residue_index"])
    fixer.missingResidues.setdefault(key, []).extend(ins["sequence"])

# 3. missing side-chain atoms (mutations, incomplete templates) + insertions
fixer.findMissingAtoms()
fixer.addMissingAtoms()
fixer.addMissingHydrogens(7.4)

topology = fixer.topology
positions = fixer.positions
n_res_before = sum(1 for _ in topology.residues())
expected = inst["surviving_residues"] + sum(
    len(x["sequence"]) for x in inst["insertions"])
assert n_res_before == expected, f"residue count {n_res_before} != {expected}"

# 4. CHARMM36 vacuum system, backbone heavy atoms restrained. Two stages:
# PDBFixer's geometric loop placement can start with severe overlaps
# (observed E0 ~1e16 kJ/mol), so relax with weak restraints first, then
# restore the strong restraint that preserves experimental state geometry.
forcefield = app.ForceField("charmm36.xml")
system = forcefield.createSystem(topology)
restraint = mm.CustomExternalForce("0.5*k*periodicdistance(x,y,z,x0,y0,z0)^2")
restraint.addPerParticleParameter("k")
restraint.addPerParticleParameter("x0")
restraint.addPerParticleParameter("y0")
restraint.addPerParticleParameter("z0")
backbone_names = {"N", "CA", "C", "O"}
pos_by_index = {a.index: positions[a.index] for a in topology.atoms()}
n_restrained = 0
for res in topology.residues():
    for atom in res.atoms():
        if atom.name in backbone_names:
            p = pos_by_index[atom.index]
            restraint.addParticle(atom.index, [
                10.0 * unit.kilojoule_per_mole / unit.nanometer ** 2,
                p.x, p.y, p.z])
            n_restrained += 1
system.addForce(restraint)

integrator = mm.LangevinIntegrator(
    310.0 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picoseconds)
platform = mm.Platform.getPlatformByName("CPU")
context = mm.Context(system, integrator, platform)
context.setPositions(positions)
e0 = context.getState(getEnergy=True).getPotentialEnergy()
# Stage 1: weak restraints, up to 20000 steps to unwind overlaps
mm.LocalEnergyMinimizer.minimize(
    context, 10.0 * unit.kilojoule_per_mole / unit.nanometer, 20000)
# Stage 2: strong restraints, pull the retained backbone back to experiment
for i in range(restraint.getNumParticles()):
    atom_idx, params = restraint.getParticleParameters(i)
    p = pos_by_index[atom_idx]
    restraint.setParticleParameters(i, atom_idx, [
        1000.0 * unit.kilojoule_per_mole / unit.nanometer ** 2,
        p.x, p.y, p.z])
restraint.updateParametersInContext(context)
mm.LocalEnergyMinimizer.minimize(
    context, 10.0 * unit.kilojoule_per_mole / unit.nanometer, 5000)
state = context.getState(getEnergy=True, getPositions=True, getForces=True)
e1 = state.getPotentialEnergy()
max_force = max(np.linalg.norm(f) for f in
                state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer))
final_pos = state.getPositions()

# PDBFixer gives inserted residues resSeq values that collide with existing
# residues (firstIndex arithmetic); downstream readers such as gemmi then
# merge colliding seqids and lose residues. Renumber sequentially 1..N,
# which also makes residue index == target position (Stage A inserted the
# target ICL3 runs at their target positions).
for i, residue in enumerate(topology.residues()):
    residue.id = str(i + 1)
    residue.insertionCode = ""

out_pdb = jobdir / "state_model.pdb"
with open(out_pdb, "w") as fh:
    app.PDBFile.writeFile(topology, final_pos, fh, keepIds=True)
report = {
    "job": inst["job"], "state": inst["state"], "backbone": inst["backbone"],
    "residues": n_res_before, "expected_residues": expected,
    "mutations_applied": mut_strings,
    "insertions": [{"target_positions": x["target_positions_1based"],
                    "sequence": x["sequence"]} for x in inst["insertions"]],
    "restrained_backbone_atoms": n_restrained,
    "restraint_schedule_kJ_per_mol_nm2": "stage1 weak 10 (overlap relaxation), stage2 strong 1000 (experimental backbone)",
    "energy_initial_kJ_per_mol": round(e0.value_in_unit(unit.kilojoule_per_mole), 2),
    "energy_final_kJ_per_mol": round(e1.value_in_unit(unit.kilojoule_per_mole), 2),
    "max_force_final_kJ_per_mol_nm": round(float(max_force), 2),
    "output_pdb": str(out_pdb),
}
(jobdir / "stage_b_report.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
