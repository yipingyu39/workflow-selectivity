#!/usr/bin/env python3
"""Build receptor-only AF3 inputs that use the experimental active Gi
complex receptor chains as explicit single-chain mmCIF templates.

Template source: 8J24 chain D (FFAR2), 8J21 chain D (FFAR3). Query/template
index maps come from pairwise alignment of the trimmed query sequence against
the experimental receptor sequence. MSA is the same trimmed deep A3M used in
the cofold attempt, with pairedMsa="".
"""
import json
from pathlib import Path

import gemmi
from Bio import Align

BASE = Path("/anew-vepfs/home/yipingyu/code/project/selectivity")
OUT = BASE / "work/active_state"
TPL_DIR = OUT / "templates"
TPL_DIR.mkdir(parents=True, exist_ok=True)

REFS = {"FFAR2": (BASE / "work/downloads/8J24/8J24.cif", "D", "2024-01-24"),
        "FFAR3": (BASE / "work/downloads/8J21/8J21.cif", "D", "2024-01-24")}
BOUNDS = {"FFAR2": (9, 274), "FFAR3": (16, 277)}
JOBS = [
    ("ffar2_wt", "FFAR2", "FFAR2_WT"),
    ("ffar2_r180a", "FFAR2", "FFAR2_R180A"),
    ("ffar2_r255a", "FFAR2", "FFAR2_R255A"),
    ("ffar2_e166l_l183m_c184a", "FFAR2", "FFAR2_E166L_L183M_C184A"),
    ("ffar3_wt", "FFAR3", "FFAR3_WT"),
    ("ffar3_r185a", "FFAR3", "FFAR3_R185A"),
    ("ffar3_r258a", "FFAR3", "FFAR3_R258A"),
]


def read_fasta(p):
    return "".join(l.strip() for l in p.read_text().splitlines() if not l.startswith(">"))


def single_chain_mmcif(src_cif, chain_id, dst, release_date):
    st = gemmi.read_structure(str(src_cif))
    keep = next(c for c in st[0] if c.name == chain_id)
    tseq = keep.get_polymer().make_one_letter_sequence()
    cloned = st.clone()
    # deleting shifts chain indices, so loop until only the target remains
    while [c.name for c in cloned[0]] != [chain_id]:
        name = next(c.name for c in cloned[0] if c.name != chain_id)
        del cloned[0][name]
    assert len(cloned[0]) == 1 and cloned[0][0].name == chain_id
    # remove non-polymer HETATM records (e.g. bound acetate/butyrate): AF3
    # templates must be a single protein chain; only the ligand (seqid 401)
    # lacks a CA, all polymer residues keep theirs
    for ch in cloned[0]:
        het_idx = [i for i, r in enumerate(ch) if not any(a.name == "CA" for a in r)]
        for i in reversed(het_idx):
            del ch[i]
    cloned.make_mmcif_document().write_file(str(dst))
    # gemmi drops _pdbx_audit_revision_history, which AF3 requires to read a
    # template release date; append a minimal loop carrying the source date.
    with open(dst, "a") as fh:
        fh.write(
            "\nloop_\n"
            "_pdbx_audit_revision_history.ordinal\n"
            "_pdbx_audit_revision_history.data_content_type\n"
            "_pdbx_audit_revision_history.major_revision\n"
            "_pdbx_audit_revision_history.minor_revision\n"
            "_pdbx_audit_revision_history.revision_date\n"
            "_pdbx_audit_revision_history.part_number\n"
            f"1 'Structure model' 1 0 {release_date} ?\n"
        )
    return tseq


def index_map(query, template):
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
    return qi, ti


def main():
    templates = {}
    for receptor, (cif, chain_id, release_date) in REFS.items():
        dst = TPL_DIR / f"{receptor}_active_template_8J{'24' if receptor == 'FFAR2' else '21'}_chainD.cif"
        tseq = single_chain_mmcif(cif, chain_id, dst, release_date)
        templates[receptor] = (dst, tseq)
        print(receptor, "template", dst.name, "len", len(tseq))

    in_dir = OUT / "af3_input_templated"
    in_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for job_tag, receptor, fasta_tag in JOBS:
        start, end = BOUNDS[receptor]
        query = read_fasta(BASE / "work/active_state/trimmed_fasta" / f"{job_tag}.fasta")
        tpl_path, tseq = templates[receptor]
        qi, ti = index_map(query, tseq)
        assert len(qi) == len(ti) and len(qi) > 0.85 * len(query)
        msa_text = (OUT / "msa" / f"{job_tag}.a3m").read_text()
        job = {
            "name": f"{job_tag}_active_templated",
            "modelSeeds": [1],
            "sequences": [
                {"protein": {
                    "id": "R",
                    "sequence": query,
                    "unpairedMsa": msa_text,
                    "pairedMsa": "",
                    "templates": [
                        {"mmcifPath": str(tpl_path),
                         "queryIndices": qi,
                         "templateIndices": ti}],
                }}
            ],
            "dialect": "alphafold3",
            "version": 1,
        }
        jp = in_dir / f"{job_tag}_active_templated.json"
        jp.write_text(json.dumps(job, indent=2) + "\n")
        manifest.append({"job": job["name"], "template": str(tpl_path),
                         "query_len": len(query), "mapped_pairs": len(qi),
                         "template_len": len(tseq)})
        print(job["name"], "pairs", len(qi), "/", len(query))
    (OUT / "active_templated_manifest.json").write_text(
        json.dumps({"strategy": "receptor-only AF3 with explicit active experimental template",
                    "jobs": manifest}, indent=2) + "\n")


if __name__ == "__main__":
    main()
