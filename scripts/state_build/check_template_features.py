#!/usr/bin/env python3
"""Offline check: featurise a templated AF3 fold input (no GPU, no weights)
and inspect whether the explicit mmCIF template actually produces non-empty
template features. Run with the AF3 bundled env:
  /anew-vepfs/home/zhiye/tools/alphafold3/env/bin/python -I \
      work/active_state/scripts/check_template_features.py <job.json>
"""
import json
import sys
from pathlib import Path

import numpy as np

from alphafold3.common import folding_input
from alphafold3.constants import chemical_components
from alphafold3.data import featurisation

job_path = Path(sys.argv[1])
fold_input = next(folding_input.load_fold_inputs_from_path(job_path))
chain = fold_input.protein_chains[0]
print("job:", fold_input.name)
print("chain:", chain.id, "seq len:", len(chain.sequence))
print("num templates on input:", len(chain.templates or ()))
if chain.templates:
    t0 = chain.templates[0]
    print("template mmcif chars:", len(t0.mmcif))
    print("map size:", len(t0.query_to_template_map))
    print("map sample:", list(sorted(t0.query_to_template_map.items()))[:5])

ccd = chemical_components.cached_ccd(user_ccd=fold_input.user_ccd)
batches = featurisation.featurise_input(fold_input, ccd=ccd, buckets=None)
batch = batches[0]
aatype = batch["template_aatype"]
mask = batch["template_atom_mask"]
pos = batch["template_atom_positions"]
print("template_aatype shape:", aatype.shape)
print("template_atom_mask shape:", mask.shape)
print("template_atom_positions shape:", pos.shape)
# slot 0 = first template; count residues with any atom present
for ti in range(aatype.shape[0]):
    n_res_with_atoms = int((mask[ti].any(axis=-1)).sum())
    n_ca = int(mask[ti][:, 1].sum())  # atom order: N, CA, C, O
    nonzero_xyz = int((np.abs(pos[ti]).sum(axis=(-1, -2)) > 0).sum())
    print(f"template slot {ti}: residues_with_atoms={n_res_with_atoms} "
          f"CA_count={n_ca} residues_with_nonzero_xyz={nonzero_xyz}")
# Where do mapped residues sit?
if chain.templates:
    qidx = np.array(sorted(chain.templates[0].query_to_template_map))
    print("mapped query indices: min", qidx.min(), "max", qidx.max(), "n", len(qidx))
    ca_mask_slot0 = mask[0][:, 1].astype(bool)
    print("CA present inside mapped region:", int(ca_mask_slot0[qidx].sum()), "/", len(qidx))
    # show a few template CA coordinates to confirm non-degenerate
    sel = qidx[ca_mask_slot0[qidx]][:5]
    print("sample template CA xyz (query idx -> xyz):")
    for i in sel:
        print(" ", int(i), np.round(pos[0, i, 1], 2))
out = Path("work/active_state/qc") / (job_path.stem + "_template_feature_check.json")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({
    "job": fold_input.name,
    "template_slots": int(aatype.shape[0]),
    "slot0_residues_with_atoms": int(mask[0].any(axis=-1).sum()),
    "slot0_ca_count": int(mask[0][:, 1].sum()),
    "mapped_query_residues": len(qidx) if chain.templates else 0,
}, indent=2) + "\n")
print("wrote", out)
