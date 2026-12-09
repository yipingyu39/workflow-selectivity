#!/usr/bin/env python3
"""Build trimmed active-state GPCR-Gi cofold AF3 inputs for seven backgrounds.

Receptor deep MSAs are derived by trimming work/msa canonical A3Ms to the
confirmed homology-matched core columns (FFAR2 9-274, FFAR3 16-277, supplied
1-based inclusive). Mutant jobs reuse the WT-trimmed homolog rows with the
query row replaced by the trimmed mutant sequence. G-protein chains carry
query-only unpaired MSA (colabfold mmseqs API unavailable at build time),
matching the convention used by the earlier receptor jobs.
"""
import json
from pathlib import Path

BASE = Path("/anew-vepfs/home/yipingyu/code/project/selectivity")
OUT = BASE / "work/active_state"
BOUNDS = {"FFAR2": (9, 274), "FFAR3": (16, 277)}
BACKGROUNDS = [
    ("ffar2_wt", "FFAR2", "FFAR2_WT"),
    ("ffar2_r180a", "FFAR2", "FFAR2_R180A"),
    ("ffar2_r255a", "FFAR2", "FFAR2_R255A"),
    ("ffar2_e166l_l183m_c184a", "FFAR2", "FFAR2_E166L_L183M_C184A"),
    ("ffar3_wt", "FFAR3", "FFAR3_WT"),
    ("ffar3_r185a", "FFAR3", "FFAR3_R185A"),
    ("ffar3_r258a", "FFAR3", "FFAR3_R258A"),
]
CANON_A3M = {"FFAR2": BASE / "work/msa/FFAR2/canonical.a3m",
             "FFAR3": BASE / "work/msa/FFAR3/canonical.a3m"}


def read_fasta(path):
    return "".join(l.strip() for l in path.read_text().splitlines() if not l.startswith(">"))


def read_a3m(path):
    headers, rows, cur = [], [], []
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            if cur:
                rows.append("".join(cur))
                cur = []
            headers.append(line)
        elif line:
            cur.append(line)
    if cur:
        rows.append("".join(cur))
    return headers, rows


def trim_a3m(rows, start, end):
    """Trim to supplied 1-based inclusive [start,end]; query is gap-free."""
    lo, hi = start - 1, end  # python slice on query columns
    trimmed = []
    for row in rows:
        col = 0
        kept = []
        for ch in row:
            if ch.islower():  # insertion relative to query
                if lo < col <= hi:
                    kept.append(ch)
                continue
            if lo <= col < hi:
                kept.append(ch)
            col += 1
        trimmed.append("".join(kept))
    return trimmed


def query_only_a3m(header, seq):
    return f"{header}\n{seq}\n"


def main():
    msa_dir = OUT / "msa"
    in_dir = OUT / "af3_input"
    fasta_dir = OUT / "trimmed_fasta"
    msa_dir.mkdir(parents=True, exist_ok=True)
    in_dir.mkdir(parents=True, exist_ok=True)
    fasta_dir.mkdir(parents=True, exist_ok=True)

    # G-protein constructs (gap-stripped experimental constructs)
    gprot = {}
    for key, chain in [("GNAI1_construct", "G"), ("GNB1", "B"), ("GNG2_construct", "N")]:
        seq = read_fasta(OUT / "g_protein" / f"{key}.fasta").replace("-", "")
        gprot[chain] = seq
        (msa_dir / f"{key}.a3m").write_text(query_only_a3m(f">query_{key}", seq))

    wt_msa_trimmed = {}
    manifest = []
    for job_tag, receptor, fasta_tag in BACKGROUNDS:
        start, end = BOUNDS[receptor]
        full_seq = read_fasta(BASE / "work/inputs" / f"{fasta_tag}.fasta")
        trim_seq = full_seq[start - 1:end]

        headers, rows = read_a3m(CANON_A3M[receptor])
        if receptor not in wt_msa_trimmed:
            wt_rows = trim_a3m(rows, start, end)
            assert wt_rows[0] == read_fasta(BASE / "work/inputs" / f"{receptor}_WT.fasta")[start - 1:end]
            wt_msa_trimmed[receptor] = (headers, wt_rows)
        headers, wt_rows = wt_msa_trimmed[receptor]
        job_rows = list(wt_rows)
        if fasta_tag != f"{receptor}_WT":
            job_rows[0] = trim_seq  # query row carries the mutant sequence
        a3m_text = "".join(f"{h}\n{r}\n" for h, r in zip(headers, job_rows))
        msa_path = msa_dir / f"{job_tag}.a3m"
        msa_path.write_text(a3m_text)

        (fasta_dir / f"{job_tag}.fasta").write_text(
            f"> {job_tag} trimmed {receptor} supplied {start}-{end} len={len(trim_seq)}\n{trim_seq}\n")

        job = {
            "name": f"{job_tag}_active_Gi_cofold",
            "modelSeeds": [1],
            "sequences": [
                {"protein": {"id": "R", "sequence": trim_seq,
                             "unpairedMsa": a3m_text, "pairedMsa": "", "templates": []}},
                {"protein": {"id": "G", "sequence": gprot["G"],
                             "unpairedMsa": query_only_a3m(">query_GNAI1_construct", gprot["G"]),
                             "pairedMsa": "", "templates": []}},
                {"protein": {"id": "B", "sequence": gprot["B"],
                             "unpairedMsa": query_only_a3m(">query_GNB1", gprot["B"]),
                             "pairedMsa": "", "templates": []}},
                {"protein": {"id": "N", "sequence": gprot["N"],
                             "unpairedMsa": query_only_a3m(">query_GNG2_construct", gprot["N"]),
                             "pairedMsa": "", "templates": []}},
            ],
            "dialect": "alphafold3",
            "version": 1,
        }
        json_path = in_dir / f"{job_tag}_active_Gi_cofold.json"
        json_path.write_text(json.dumps(job, indent=2) + "\n")
        manifest.append({"job": job["name"], "receptor": receptor, "background": fasta_tag,
                         "trim": f"{start}-{end}", "receptor_len": len(trim_seq),
                         "msa_seqs": len(job_rows), "json": str(json_path)})
        print(job["name"], "receptor", len(trim_seq), "msa", len(job_rows),
              "chains", [(c["protein"]["id"], len(c["protein"]["sequence"])) for c in job["sequences"]])

    (OUT / "active_cofold_manifest.json").write_text(json.dumps(
        {"strategy": "receptor+Gi heterotrimer cofold, no templates",
         "g_protein": {"G": "GNAI1 engineered construct from 8J21 chain C (gap-stripped)",
                       "B": "GNB1 full length 8J21 chain A",
                       "N": "GNG2 construct 8J21 chain E"},
         "boundaries": BOUNDS, "jobs": manifest}, indent=2) + "\n")


if __name__ == "__main__":
    main()
