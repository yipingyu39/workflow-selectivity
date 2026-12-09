#!/usr/bin/env python3
"""Trim the seven existing inactive-candidate AF3 CIFs to the matched core.

Boundaries (supplied 1-based inclusive): FFAR2 9-274, FFAR3 16-277.
Original residue numbering is retained on the trimmed derivatives so every
kept residue maps directly back to the full-length model and supplied FASTA.
"""
import json
from pathlib import Path

import gemmi

BASE = Path("/anew-vepfs/home/yipingyu/code/project/selectivity")
OUT = BASE / "work/active_state/inactive_trimmed"
BOUNDS = {"ffar2": (9, 274), "ffar3": (16, 277)}
JOBS = [
    "ffar2_wt", "ffar2_r180a", "ffar2_r255a", "ffar2_e166l_l183m_c184a",
    "ffar3_wt", "ffar3_r185a", "ffar3_r258a",
]


def read_fasta(path):
    return "".join(l.strip() for l in path.read_text().splitlines() if not l.startswith(">"))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = {}
    for job in JOBS:
        key = "ffar2" if job.startswith("ffar2") else "ffar3"
        start, end = BOUNDS[key]
        src = BASE / f"work/af3_output/{job}/{job}_model.cif"
        st = gemmi.read_structure(str(src))
        chain = st[0][0]
        # integer positions outside the kept window; delete from the end so
        # earlier indices stay valid (original residue numbering is retained)
        drop_idx = [i for i, r in enumerate(chain)
                    if r.seqid.num < start or r.seqid.num > end]
        for i in reversed(drop_idx):
            del chain[i]
        poly = chain.get_polymer()
        got = poly.make_one_letter_sequence()
        expected = read_fasta(BASE / f"work/active_state/trimmed_fasta/{job}.fasta")
        assert got == expected, f"{job}: {got} != {expected}"
        kept_span = (poly[0].seqid.num, poly[-1].seqid.num)
        dst = OUT / f"{job}_inactive_core.cif"
        st.make_mmcif_document().write_file(str(dst))
        report[job] = {"source": str(src), "trimmed_cif": str(dst),
                       "kept_supplied_range": f"{start}-{end}", "residues": len(got),
                       "retained_numbering_span": kept_span,
                       "removed_n": start - 1, "removed_c": (311 if key == "ffar2" else 314) - end,
                       "sequence_verified": got == expected}
        print(job, "kept", len(got), "span", kept_span)
    (OUT / "inactive_trim_manifest.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
