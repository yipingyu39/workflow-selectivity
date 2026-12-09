#!/usr/bin/env python3
"""Build 8Y6Y-templated inactive AF3 inputs for the 4 FFAR2 constructs.

The first inactive batch used 8J23-A, but its own TM6 is active-like
(internal R3.50-TM6 = 17.6 A, in the active band), and receptor-only AF3 folds
all FFAR2 routes to an intermediate ~17.1 A. The only experimental inactive
FFAR2 structure is 8Y6Y (antagonist GLPG0974; internal 16.56 A). Its chain A
already has the b562 fusion excised - the 208->318 seqid jump is just a
numbering gap with no fusion atoms - so it is used directly as a single-chain
inactive template, with the unresolved 151-157 loop left for AF3 to fill from
the deep MSA.

Outputs 4 fold-input JSONs (FFAR2 only; FFAR3 inactive models are already
reliably inactive at ~16 A and are unchanged) under af3_input_inactive_8y6y/.
Run with system anaconda python (BioPython + gemmi):
    python3 -I build_inactive_8y6y_af3_inputs.py
"""
import json
from pathlib import Path

import gemmi
from Bio import Align

BASE = Path("/anew-vepfs/home/yipingyu/code/project/selectivity")
OUT = BASE / "work" / "active_state"
TPL_DIR = OUT / "templates"
IN_DIR = OUT / "af3_input_inactive_8y6y"
IN_DIR.mkdir(parents=True, exist_ok=True)

INACTIVE_CIF = OUT / "rcsb/inactive_candidates/8Y6Y.cif"
INACTIVE_CHAIN = "A"
INACTIVE_DATE = "2024-02-03"  # initial deposition; revision 2025-04-02

JOBS = [
    "ffar2_wt",
    "ffar2_r180a",
    "ffar2_r255a",
    "ffar2_e166l_l183m_c184a",
]

AUDIT_LOOP = (
    "\nloop_\n"
    "_pdbx_audit_revision_history.ordinal\n"
    "_pdbx_audit_revision_history.data_content_type\n"
    "_pdbx_audit_revision_history.major_revision\n"
    "_pdbx_audit_revision_history.minor_revision\n"
    "_pdbx_audit_revision_history.revision_date\n"
    "_pdbx_audit_revision_history.part_number\n"
    f"1 'Structure model' 1 0 {INACTIVE_DATE} ?\n"
)


def read_fasta(p: Path) -> str:
    return "".join(l.strip() for l in p.read_text().splitlines() if not l.startswith(">"))


def single_chain_template(src: Path, chain_id: str, dst: Path) -> str:
    st = gemmi.read_structure(str(src))
    keep = next(c for c in st[0] if c.name == chain_id)
    tseq = "".join(
        gemmi.find_tabulated_residue(r.name).one_letter_code.upper()
        for r in keep if getattr(r, "het_flag", "") == "A"
    )
    cloned = st.clone()
    while [c.name for c in cloned[0]] != [chain_id]:
        name = next(c.name for c in cloned[0] if c.name != chain_id)
        del cloned[0][name]
    for ch in cloned[0]:  # drop any non-polymer HETATM, keep the pure receptor
        het_idx = [i for i, r in enumerate(ch) if not any(a.name == "CA" for a in r)]
        for i in reversed(het_idx):
            del ch[i]
    cloned.make_mmcif_document().write_file(str(dst))
    with open(dst, "a") as fh:  # gemmi drops the audit history AF3 requires
        fh.write(AUDIT_LOOP)
    return tseq


def index_map(query: str, template: str):
    a = Align.PairwiseAligner()
    a.mode = "global"
    a.open_gap_score = -10
    a.extend_gap_score = -0.5
    al = a.align(query, template)[0].aligned
    qi, ti = [], []
    for (q0, q1), (t0, t1) in zip(al[0], al[1]):
        for x, y in zip(range(q0, q1), range(t0, t1)):
            qi.append(x)
            ti.append(y)
    assert len(qi) == len(ti) and len(qi) > 0.85 * len(query)
    return qi, ti


def main():
    tpl_path = TPL_DIR / "FFAR2_inactive_template_8Y6Y_chainA.cif"
    tseq = single_chain_template(INACTIVE_CIF, INACTIVE_CHAIN, tpl_path)
    print(f"inactive template {tpl_path.name} len={len(tseq)}")

    manifest = []
    for job_tag in JOBS:
        query = read_fasta(OUT / "trimmed_fasta" / f"{job_tag}.fasta")
        qi, ti = index_map(query, tseq)
        msa_text = (OUT / "msa" / f"{job_tag}.a3m").read_text()
        job = {
            "name": f"{job_tag}_inactive8y6y_templated",
            "modelSeeds": [1],
            "sequences": [
                {"protein": {
                    "id": "R",
                    "sequence": query,
                    "unpairedMsa": msa_text,
                    "pairedMsa": "",
                    "templates": [
                        {"mmcifPath": str(tpl_path),
                         "queryIndices": qi, "templateIndices": ti}
                    ],
                }}
            ],
            "dialect": "alphafold3",
            "version": 1,
        }
        jp = IN_DIR / f"{job_tag}_inactive8y6y_templated.json"
        jp.write_text(json.dumps(job, indent=2) + "\n")
        manifest.append({"job": job["name"], "query_len": len(query),
                        "mapped_pairs": len(qi), "template": str(tpl_path)})
        print(f"{job['name']:42s} query={len(query):3d} mapped={len(qi):3d} "
              f"tmax={max(ti)}")

    (OUT / "inactive_8y6y_manifest.json").write_text(
        json.dumps({"strategy": "FFAR2-only inactive AF3 on true-inactive 8Y6Y-A "
                                "(fusion already excised); FFAR3 unchanged",
                    "jobs": manifest}, indent=2) + "\n")
    print("wrote", IN_DIR)


if __name__ == "__main__":
    main()
