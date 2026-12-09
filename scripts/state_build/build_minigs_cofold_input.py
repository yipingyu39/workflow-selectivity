#!/usr/bin/env python3
"""Build a 2-chain AF3 active-state cofold input: FFAR2 receptor + mini-Gs alpha.

Chain reduction vs the earlier Gi heterotrimer job (R/G/B/N, 4 protein chains):
a single engineered mini-Gs alpha chain replaces G(i) alpha + Gbeta + Ggamma +
Nb35, so the AF3 job has exactly two protein chains. Templates are downloaded
RCSB mmCIFs treated as untrusted input and reduced to single protein chains.

  Receptor chain R : ffar2_wt trimmed query, deep A3M, 8J24 chain D template.
  mini-Gs  chain G : 8YN3 chain A (H2-miniGs, 2.56 A) primary template,
                     6GDG chain D (A2A-miniGs) secondary coverage template,
                     template-only (no GNAS/miniGs MSA is available).

Run with an isolated interpreter:  python3 -I build_minigs_cofold_input.py
"""
import json
from pathlib import Path

import gemmi
from Bio import Align

BASE = Path("/anew-vepfs/home/yipingyu/code/project/selectivity")
OUT = BASE / "work/active_state"
TPL_DIR = OUT / "templates"
TPL_DIR.mkdir(parents=True, exist_ok=True)
IN_DIR = OUT / "af3_input_minigs"
IN_DIR.mkdir(parents=True, exist_ok=True)

# source CIF, chain, release/deposition date used for the AF3 audit-revision loop
MINIGS_SOURCES = [
    ("8YN3", OUT / "rcsb/minigs_templates/8YN3.cif", "A", "2024-03-10"),
    ("6GDG", OUT / "rcsb/minigs_templates/6GDG.cif", "D", "2018-04-23"),
]
RECEPTOR_TEMPLATE = TPL_DIR / "FFAR2_active_template_8J24_chainD.cif"
RECEPTOR_QUERY = OUT / "trimmed_fasta/ffar2_wt.fasta"
RECEPTOR_MSA = OUT / "msa/ffar2_wt.a3m"

AUDIT_LOOP = (
    "\nloop_\n"
    "_pdbx_audit_revision_history.ordinal\n"
    "_pdbx_audit_revision_history.data_content_type\n"
    "_pdbx_audit_revision_history.major_revision\n"
    "_pdbx_audit_revision_history.minor_revision\n"
    "_pdbx_audit_revision_history.revision_date\n"
    "_pdbx_audit_revision_history.part_number\n"
    "1 'Structure model' 1 0 {date} ?\n"
)


def read_fasta(p: Path) -> str:
    return "".join(l.strip() for l in p.read_text().splitlines() if not l.startswith(">"))


# gemmi's make_one_letter_sequence() inserts '-' gap markers at residue-numbering
# jumps (the engineered mini-Gs linker deletion), which both pollutes the AF3
# alphabet and desyncs residue indices. Derive letters from the real AA residues.
AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
}


def residue_sequence(chain) -> str:
    letters = [AA3TO1[r.name] for r in chain if getattr(r, "het_flag", "") == "A"]
    assert all(c in "ACDEFGHIKLMNPQRSTVWY" for c in letters), "non-standard mini-Gs residue"
    return "".join(letters)


def single_chain_mmcif(src: Path, chain_id: str, dst: Path, release_date: str) -> str:
    """Reduce a multi-chain CIF to one protein chain and add the AF3 date loop."""
    st = gemmi.read_structure(str(src))
    keep = next(c for c in st[0] if c.name == chain_id)
    tseq = residue_sequence(keep)
    cloned = st.clone()
    while [c.name for c in cloned[0]] != [chain_id]:
        name = next(c.name for c in cloned[0] if c.name != chain_id)
        del cloned[0][name]
    assert len(cloned[0]) == 1 and cloned[0][0].name == chain_id
    for ch in cloned[0]:  # drop any non-polymer HETATM (no CA); keep pure protein
        het_idx = [i for i, r in enumerate(ch) if not any(a.name == "CA" for a in r)]
        for i in reversed(het_idx):
            del ch[i]
    cloned.make_mmcif_document().write_file(str(dst))
    with open(dst, "a") as fh:  # gemmi drops the audit history AF3 requires
        fh.write(AUDIT_LOOP.format(date=release_date))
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
    return qi, ti


def main() -> None:
    # --- mini-Gs templates and query ---
    minigs_templates = []
    primary_seq = None
    for tag, src, chain, date in MINIGS_SOURCES:
        dst = TPL_DIR / f"minigs_template_{tag}_chain{chain}.cif"
        tseq = single_chain_mmcif(src, chain, dst, date)
        minigs_templates.append((tag, dst, tseq))
        print(f"mini-Gs template {tag} chain {chain}: {dst.name} resolved_len={len(tseq)}")
        if primary_seq is None:
            primary_seq = tseq  # 8YN3 chain A defines the query construct

    # The query is the engineered construct captured by the best-resolved primary
    # template, so the primary mapping is identity over the full construct.
    minigs_query = primary_seq
    templates_block = []
    for tag, dst, tseq in minigs_templates:
        qi, ti = index_map(minigs_query, tseq)
        assert len(qi) == len(ti) and len(qi) > 0.80 * len(minigs_query), tag
        templates_block.append({
            "mmcifPath": str(dst), "queryIndices": qi, "templateIndices": ti,
        })
        print(f"  {tag} mapped pairs={len(qi)}/{len(minigs_query)}")

    # --- receptor chain (reuse the proven 8J24-D templated receptor mapping) ---
    receptor_query = read_fasta(RECEPTOR_QUERY)
    # rebuild receptor template sequence from the already-reduced single-chain CIF
    r_st = gemmi.read_structure(str(RECEPTOR_TEMPLATE))
    receptor_template_seq = residue_sequence(r_st[0][0])
    r_qi, r_ti = index_map(receptor_query, receptor_template_seq)
    assert len(r_qi) == len(r_ti) and len(r_qi) > 0.85 * len(receptor_query)
    receptor_msa = RECEPTOR_MSA.read_text()
    print(f"receptor query={len(receptor_query)} mapped pairs={len(r_qi)}")

    job = {
        "name": "ffar2_wt_active_minigs_cofold",
        "modelSeeds": [1],
        "sequences": [
            {"protein": {
                "id": "R",
                "sequence": receptor_query,
                "unpairedMsa": receptor_msa,
                "pairedMsa": "",
                "templates": [
                    {"mmcifPath": str(RECEPTOR_TEMPLATE),
                     "queryIndices": r_qi, "templateIndices": r_ti},
                ],
            }},
            {"protein": {
                "id": "G",
                "sequence": minigs_query,
                "unpairedMsa": "",
                "pairedMsa": "",
                "templates": templates_block,
            }},
        ],
        "dialect": "alphafold3",
        "version": 1,
    }
    jp = IN_DIR / "ffar2_wt_active_minigs_cofold.json"
    jp.write_text(json.dumps(job, indent=2) + "\n")

    manifest = {
        "strategy": "2-chain AF3 active cofold: FFAR2 receptor + single mini-Gs alpha "
                    "(Gi heterotrimer/Gbeta/Ggamma/Nb removed)",
        "job_json": str(jp),
        "chains": {
            "R": {"query_len": len(receptor_query), "template": "8J24 chain D",
                  "mapped_pairs": len(r_qi), "msa": str(RECEPTOR_MSA)},
            "G": {"query_len": len(minigs_query),
                  "templates": [
                      {"source": tag, "path": str(dst), "template_len": len(tseq),
                       "mapped_pairs": len(tb["queryIndices"])}
                      for (tag, dst, tseq), tb in zip(minigs_templates, templates_block)
                  ],
                  "msa": "none (template-only; no GNAS/miniGs MSA available)"},
        },
    }
    (OUT / "minigs_cofold_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("wrote", jp)


if __name__ == "__main__":
    main()
