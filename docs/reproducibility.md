# Reproducibility Notes

## Experiment-anchored state construction

The state-build scripts implement a two-state endpoint lineage for each receptor background:

1. Extract a single experimental receptor backbone.
2. Match it to the trimmed target sequence.
3. Remove backbone-exclusive residues and preserve a mapping for additions.
4. Apply the recorded target substitutions and internal loop insertions.
5. Validate target sequence identity, retained-backbone displacement, experimental-reference geometry, and file hashes.
6. Align accepted models into a shared reference frame.

For FFAR2, active models use 8J24 chain D; inactive models use 8Y6Y chain A. Receptor-only AF3 outputs are retained as supplementary evidence and are not state endpoints for the new activation PMF.

## RMSD-CV PMF acceptance gates

No umbrella campaign should be submitted until all gates in `protocols/cv_pmf_rmsd_v2_protocol.json` pass. In particular, the active and inactive endpoints must be rebuilt/equilibrated independently in the same membrane/ligand environment, and the actual topology-mapped PLUMED reference/masks must be checked with both PLUMED driver and an independent implementation.

GPU telemetry is operational telemetry only; it is never an automatic termination condition.

## OPES pilot

The retained OPES validation artifact records the completed 20 ns ligand-RMSD OPES_METAD pilot with `BARRIER=20 kJ mol^-1`, `SIGMA=0.02 nm`, and `PACE=100` steps. It is ligand-pose sampling, not an activation free-energy calculation.
