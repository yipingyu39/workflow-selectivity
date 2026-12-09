#!/usr/bin/env python3
"""Relax the two junction peptide bonds after an AF3 ECL2 transplant.

The transplanted loop sits in a different local conformation from the
experimental backbone, so the boundary peptide bonds (140C-141N, 154C-155N)
start far from ideal. We add hydrogens, then run staged CHARMM36 vacuum
minimization with tiered positional restraints that protect the experimental
core and the loop backbone while letting the junction geometry close.

Run with the relax env (OpenMM 8.1.2, PDBFixer, charmm36.xml):
  relax/bin/python -I relax_ecl2_junction.py <repaired_heavy.pdb>
      <loop_lo> <loop_hi> <out.pdb>
"""
import sys
from pathlib import Path

import numpy as np
from pdbfixer import PDBFixer
from openmm import app, unit
import openmm as mm

in_pdb, lo, hi, out_pdb = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
loop = set(range(lo, hi + 1))
backbone = {"N", "CA", "C", "O"}

fixer = PDBFixer(filename=in_pdb)
fixer.missingResidues = {}  # PDBFixer 1.9 needs this before findMissingAtoms
fixer.findMissingAtoms()
fixer.addMissingAtoms()
fixer.addMissingHydrogens(7.0)
top, pos = fixer.topology, fixer.positions

forcefield = app.ForceField("charmm36.xml")
system = forcefield.createSystem(top)

# Tiered heavy-atom positional restraints.
restraint = mm.CustomExternalForce(
    "0.5*k*periodicdistance(x,y,z,x0,y0,z0)^2")
restraint.addPerParticleParameter("k")
for p in ("x0", "y0", "z0"):
    restraint.addPerParticleParameter(p)

k_core = 1000.0   # everything outside the loop, and loop backbone
k_loop_bb = 400.0  # loop backbone: firm but able to close the junction
k_loop_sc = 50.0   # loop side chains: free to repack
counts = {"core": 0, "loop_bb": 0, "loop_sc": 0}
for res in top.residues():
    rid = int(res.id)
    for atom in res.atoms():
        if atom.element.symbol == "H":
            continue
        if rid not in loop:
            k, tag = k_core, "core"
        elif atom.name in backbone:
            k, tag = k_loop_bb, "loop_bb"
        else:
            k, tag = k_loop_sc, "loop_sc"
        p = pos[atom.index]
        restraint.addParticle(atom.index, [
            k * unit.kilojoule_per_mole / unit.nanometer ** 2,
            p.x, p.y, p.z])
        counts[tag] += 1
system.addForce(restraint)

integrator = mm.LangevinIntegrator(
    310.0 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picoseconds)
ctx = mm.Context(system, integrator, mm.Platform.getPlatformByName("CPU"))
ctx.setPositions(pos)
e0 = ctx.getState(getEnergy=True).getPotentialEnergy()
# Stage 1: unwind junction strain with the tiered restraints
mm.LocalEnergyMinimizer.minimize(
    ctx, 10.0 * unit.kilojoule_per_mole / unit.nanometer, 30000)
# Stage 2: pull core and loop backbone hard back toward the input geometry
for i in range(restraint.getNumParticles()):
    idx, params = restraint.getParticleParameters(i)
    res = next(r for r in top.residues() if any(a.index == idx for a in r.atoms()))
    name = next(a.name for a in res.atoms() if a.index == idx)
    rid = int(res.id)
    target_k = k_core if (rid not in loop or name in backbone) else k_loop_sc
    restraint.setParticleParameters(i, idx, [
        target_k * unit.kilojoule_per_mole / unit.nanometer ** 2,
        params[1], params[2], params[3]])
restraint.updateParametersInContext(ctx)
mm.LocalEnergyMinimizer.minimize(
    ctx, 10.0 * unit.kilojoule_per_mole / unit.nanometer, 10000)

state = ctx.getState(getEnergy=True, getPositions=True, getForces=True)
e1 = state.getPotentialEnergy()
fmax = max(np.linalg.norm(f) for f in
           state.getForces(asNumpy=True).value_in_unit(
               unit.kilojoule_per_mole / unit.nanometer))
final = state.getPositions()
with open(out_pdb, "w") as fh:
    app.PDBFile.writeFile(top, final, fh, keepIds=True)

print(f"restrained heavy atoms: {counts}")
print(f"E0={e0.value_in_unit(unit.kilojoule_per_mole):.1f} "
      f"E1={e1.value_in_unit(unit.kilojoule_per_mole):.1f} kJ/mol  Fmax={fmax:.1f}")
print(f"wrote {out_pdb}")
