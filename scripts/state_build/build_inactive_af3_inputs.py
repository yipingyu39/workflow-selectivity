#!/usr/bin/env python3
"""Build receptor-only AF3 inputs for the 7 inactive-state receptor models.

Why these templates:
  - inactive FFAR2 (4 constructs): 8J23 chain A, apo FFAR2 inactive cryo-EM,
    258-AA pure receptor chain, 97.7% identity to the FFAR2 trimmed query.
  - inactive FFAR3 (3 constructs): no FFAR3 inactive experimental structure
    exists (8JEI/9JKS are HCAR3/GPR109B and are forbidden). The closest
    inactive-state donor is 8J23-A (48.4% identity); the conserved class-A
    GPCR transmembrane core still supplies the inactive backbone geometry, so
    it is used as a cross-receptor template rather than an active 8J21 template
    (which would bias toward the active state) or no template (uncontrolled).

Each job inlines the same trimmed deep A3M used for the active runs and uses one
single-chain mmCIF template with the AF3-required audit-revision date loop.
Run with the system anaconda python (BioPython + gemmi):
    python3 -I build_inactive_af3_inputs.py
"""
import json
from pathlib import Path

import gemmi
from Bio import Align

BASE = Path("/anew-vepfs/home/yipingyu/code/project/selectivity")
OUT = BASE / "work/active_state"
TPL_DIR = OUT / "templates"
IN_DIR = OUT / "af3_input_inactive"
IN_DIR.mkdir(parents=True, exist_ok=True)

INACTIVE_CIF = OUT / "rcsb/inactive_candidates/8J23.cif"
INACTIVE_CHAIN = "A"
INACTIVE_DATE = "2023-04-14"

# construct -> receptor family
JOBS = [
    ("ffar2_wt", "FFAR2"),
    ("ffar2_r180a", "FFAR2"),
    ("ffar2_r255a", "FFAR2"),
    ("ffar2_e166l_l183m_c184a", "FFAR2"),
    ("ffar3_wt", "FFAR3"),
    ("ffar3_r185a", "FFAR3"),
    ("ffar3_r258a", "FFAR3"),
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
    for ch in cloned[0]:  # drop non-polymer HETATM, keep a single protein chain
        het_idx = [i for i, r in enumerate(ch) if not any(a.name == "CA" for a in r)]
        for i in reversed(het_idx):
            del ch[i]
    cloned.make_mmcif_document().write_file(str(dst))
    with open(dst, "a") as fh:  # gemmi drops the audit history AF3 requires
        fh.write(AUDIT_LOOP)
    return tseq


def index_map(query: str, template: str, min_coverage: float):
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
    assert len(qi) == len(ti) and len(qi) > min_coverage * len(query)
    return qi, ti


def main():
    tpl_path = TPL_DIR / "FFAR_inactive_template_8J23_chainA.cif"
    tseq = single_chain_template(INACTIVE_CIF, INACTIVE_CHAIN, tpl_path)
    print(f"inactive template {tpl_path.name} len={len(tseq)}")

    manifest = []
    for job_tag, receptor in JOBS:
        query = read_fasta(OUT / "trimmed_fasta" / f"{job_tag}.fasta")
        # cross-receptor (FFAR3) coverage is lower; same-family FFAR2 stays strict.
        min_cov = 0.40 if receptor == "FFAR3" else 0.85
        qi, ti = index_map(query, tseq, min_cov)
        msa_text = (OUT / "msa" / f"{job_tag}.a3m").read_text()
        job = {
            "name": f"{job_tag}_inactive_templated",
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
        jp = IN_DIR / f"{job_tag}_inactive_templated.json"
        jp.write_text(json.dumps(job, indent=2) + "\n")
        manifest.append({"job": job["name"], "receptor": receptor,
                        "query_len": len(query), "mapped_pairs": len(qi),
                        "template": str(tpl_path)})
        print(f"{job['name']:42s} query={len(query):3d} mapped={len(qi):3d}")

    (OUT / "inactive_templated_manifest.json").write_text(
        json.dumps({"strategy": "receptor-only AF3 inactive with 8J23-A template "
                                "(cross-receptor for FFAR3)", "jobs": manifest},
                   indent=2) + "\n")
    print("wrote", IN_DIR)


if __name__ == "__main__":
    main()
