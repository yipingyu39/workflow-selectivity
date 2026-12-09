#!/usr/bin/env python3
"""TM6 state classification for the 7 inactive-templated AF3 receptors.

Confirms that folding against the inactive 8J23-A template actually yields
inactive-state TM6 geometry (closer to inactive 8Y6Y-A than active 8J24-D /
8J21-D, internal R3.50-TM6 in the ~16-16.8 inactive band). Reuses the calibrated
primitives in final_state_classification.py; receptor-only AF3 outputs carry a
single chain (R), so the default first-chain selection is correct.

Run with system anaconda python (gemmi + BioPython):
    python3 -I classify_inactive_af3.py
"""
from __future__ import annotations

import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from final_state_classification import BASE, classify

OUT_DIR = f"{BASE}/work/active_state/af3_output_inactive"
OUT_JSON = f"{BASE}/work/active_state/qc/inactive_af3_tm6_classification.json"


def main():
    rows = []
    for cif in sorted(glob.glob(f"{OUT_DIR}/*/*_model.cif")):
        job = os.path.basename(os.path.dirname(cif))
        tag = job.replace("_inactive_templated", "")
        receptor = "FFAR3" if tag.startswith("ffar3") else "FFAR2"
        row = {"intended_state": "inactive", "job": job, "receptor": receptor}
        row.update(classify(cif, receptor))
        rows.append(row)
        print(f"{tag:34s} act={row['tm6tip_vs_active_ref_A']:6.2f} "
              f"inact={row['tm6tip_vs_inactive_ref_A']:6.2f} "
              f"internal={row['internal_R3.50_TM6tip_A']:6.2f} -> {row['state_call']}")

    correct = [r for r in rows if r["state_call"] == "inactive-like"]
    out = {
        "template": "8J23-A (apo inactive FFAR2); cross-receptor donor for FFAR3",
        "rule": "lower TM6-tip CA displacement decides state; internal R3.50-TM6 "
                "inactive band ~16-16.8 A vs active ~17.5-18 A",
        "n": len(rows),
        "n_inactive_like": len(correct),
        "all_inactive_like": len(correct) == len(rows) and len(rows) > 0,
        "rows": rows,
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\ninactive-like {len(correct)}/{len(rows)}; wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
