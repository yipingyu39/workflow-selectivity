# FFAR2 Selectivity Workflow

Reproducible protocol and analysis code for FFAR2–C2 state modelling, conventional MD, ligand-RMSD OPES, and the redesigned activation PMF workflow.

## Scope

The repository contains source code and compact validation/protocol artifacts only. It deliberately excludes trajectories, checkpoints, topology bundles, AF3 raw predictions, queue configuration, and credentials.

## State-model lineage

The endpoint models are experiment-anchored rather than receptor-only AF3 labels:

| State | FFAR2 structural anchor |
| --- | --- |
| Active | 8J24 chain D |
| Inactive | 8Y6Y chain A |

For each sequence background, the construction pipeline retains the state-defining backbone, applies target-sequence substitutions and documented loop handling, then validates sequence, backbone retention, and state geometry. `workflow/workflow.json` contains the full design and provenance record.

## Current activation PMF protocol

`protocols/cv_pmf_rmsd_v2_protocol.json` is the governing protocol for future activation PMF calculations.

- Start from the experiment-anchored inactive endpoint.
- Target the genotype-matched experiment-anchored active endpoint.
- CV: activation-ridge/TM6-tip Cα RMSD to the active target **after fitting an activation-insensitive receptor core**.
- The historical Tyr100–TM6 COM distance PMF is retained only as historical coordinate-restrained data and must not be merged with the RMSD-CV PMF.
- A PLUMED-driver endpoint check, independent structural check, short unbiased endpoint screens, dual-reference classification, microswitch validation, and one clean restrained pilot are required before umbrella fan-out.

## Layout

```text
protocols/       Current and historical protocol records
scripts/         State construction, validation, production, and analysis scripts
validation/      Compact state-build and OPES pilot validation artifacts
workflow/        Consolidated workflow record
docs/            Operational and reproducibility notes
```

## Requirements

The scripts were developed with Python 3, NumPy, Biopython, Gemmi, MDAnalysis, Matplotlib, GROMACS 2023.5, and PLUMED 2.9. They retain original absolute-path assumptions for provenance; adapt `BASE`/`ROOT` values or wrap them in a site-specific configuration before execution.

## Data policy

Do not commit simulation trajectories (`*.xtc`, `*.trr`), checkpoints (`*.cpt`), energy files (`*.edr`), raw AF3 outputs, queue credentials, access tokens, or private storage configuration.
