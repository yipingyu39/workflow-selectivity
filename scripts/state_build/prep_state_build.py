#!/usr/bin/env python3
"""Stage A of experiment-anchored state building.

For every (receptor background, state) pair produce, from an experimental
backbone:
  - a clean single-chain PDB with backbone-exclusive residues deleted and
    surviving residues renumbered sequentially 1..N;
  - instructions.json telling the PDBFixer/OpenMM stage which point mutations
    and which internal missing-residue insertions to apply, plus the covered
    target span (terminal target-only segments are NOT modelled, recorded as
    coverage limits instead).

Backbones:
  FFAR2 active   <- 8J24 chain D (Gi complex, acetate)
  FFAR3 active   <- 8J21 chain D (Gi complex, butyrate)
  FFAR2 inactive <- 8Y6Y chain A (GLPG0974 antagonist, no G protein)
  FFAR3 inactive <- 8Y6Y chain A, FFAR3 sequence threaded (~50% identity,
                    inactive main chain retained by construction)

Run with the base python (gemmi + biopython), not the relax env.
"""
import json
from pathlib import Path

import gemmi
from Bio import Align
from Bio.Data.PDBData import protein_letters_3to1

BASE = Path("/anew-vepfs/home/yipingyu/code/project/selectivity")
OUT = BASE / "work/state_build"
AA3 = {v: k for k, v in protein_letters_3to1.items() if len(k) == 3}
# gemmi uses e.g. HIS/MSE conventions; standard 20 only appear here
AA3["X"] = "GLY"  # safety, no X expected in these sequences

BACKBONES = {
    "8J24D": (BASE / "work/downloads/8J24/8J24.cif", "D"),
    "8J21D": (BASE / "work/downloads/8J21/8J21.cif", "D"),
    "8Y6YA": (BASE / "work/active_state/rcsb/inactive_candidates/8Y6Y.cif", "A"),
}
JOBS = {
    "active": {
        "ffar2_wt": "8J24D", "ffar2_r180a": "8J24D", "ffar2_r255a": "8J24D",
        "ffar2_e166l_l183m_c184a": "8J24D",
        "ffar3_wt": "8J21D", "ffar3_r185a": "8J21D", "ffar3_r258a": "8J21D",
    },
    "inactive": {
        "ffar2_wt": "8Y6YA", "ffar2_r180a": "8Y6YA", "ffar2_r255a": "8Y6YA",
        "ffar2_e166l_l183m_c184a": "8Y6YA",
        "ffar3_wt": "8Y6YA", "ffar3_r185a": "8Y6YA", "ffar3_r258a": "8Y6YA",
    },
}


def read_fasta(p):
    return "".join(l.strip() for l in p.read_text().splitlines() if not l.startswith(">"))


def align_blocks(target, backbone_seq):
    a = Align.PairwiseAligner()
    a.mode = "global"
    a.open_gap_score = -10
    a.extend_gap_score = -0.5
    al = a.align(target, backbone_seq)[0].aligned
    matched = [(q, r) for (q0, q1), (r0, r1) in zip(al[0], al[1])
               for q, r in zip(range(q0, q1), range(r0, r1))]
    q_cov = {q for q, _ in matched}
    r_cov = {r for _, r in matched}
    q_gaps = [i for i in range(len(target)) if i not in q_cov]
    r_gaps = [i for i in range(len(backbone_seq)) if i not in r_cov]
    return matched, q_gaps, r_gaps


def spans(indices):
    out = []
    for i in sorted(indices):
        if out and i == out[-1][1] + 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return out


def main():
    manifest = []
    for state, jobs in JOBS.items():
        for tag, bb_name in jobs.items():
            cif, wanted_chain = BACKBONES[bb_name]
            target = read_fasta(BASE / "work/active_state/trimmed_fasta" / f"{tag}.fasta")
            st = gemmi.read_structure(str(cif))
            # single target chain only
            while [c.name for c in st[0]] != [wanted_chain]:
                name = next(c.name for c in st[0] if c.name != wanted_chain)
                del st[0][name]
            ch = st[0][0]
            # drop HET/no-CA residues (bound ligand etc.); keep polymer coords
            het_idx = [i for i, r in enumerate(ch)
                       if not any(a.name == "CA" for a in r)]
            for i in reversed(het_idx):
                del ch[i]
            # polymer.make_one_letter_sequence() includes unresolved entity
            # residues; build the resolved sequence from present residues only
            bb_seq = "".join(
                gemmi.find_tabulated_residue(r.name).one_letter_code.upper()
                for r in ch)
            assert len(bb_seq) == len(ch), "one CA per polymer residue assumed"

            matched, q_gaps, r_gaps = align_blocks(target, bb_seq)
            r_to_q = {r: q for q, r in matched}

            # delete backbone-exclusive residues (backbone index), reversed
            for r in reversed(r_gaps):
                del ch[r]
            # surviving backbone residues in chain order with target positions
            survivors = [(new_i, r_to_q[old_r])
                         for new_i, old_r in enumerate(r for r in range(len(bb_seq))
                                                       if r not in set(r_gaps))]
            # sequential renumbering 1..N; keep chain id A for PDBFixer
            ch.name = "A"
            for new_i, _ in survivors:
                res = ch[new_i]
                res.seqid = gemmi.SeqId(new_i + 1, " ")
            st.renumber_models()

            jobdir = OUT / state / tag
            jobdir.mkdir(parents=True, exist_ok=True)
            pdb_path = jobdir / "backbone_prepared.pdb"
            st.write_pdb(str(pdb_path))

            # mutations at surviving residues
            mutations = []
            old_seq = {}
            for new_i, q in survivors:
                old1 = bb_seq[[r for r in range(len(bb_seq))
                               if r not in set(r_gaps)][new_i]]
                new1 = target[q]
                old_seq[new_i + 1] = old1
                if old1 != new1:
                    mutations.append([new_i + 1, AA3[old1], AA3[new1],
                                      q + 1, old1, new1])

            # internal target-only runs -> PDBFixer insertions;
            # anchor = number of surviving residues preceding the run
            # (PDBFixer missingResidues key: (chain index, residue index))
            insertions = []
            terminal_lo, terminal_hi = [], []
            covered_q = sorted(q for _, q in survivors)
            for lo, hi in spans(q_gaps):
                aa3 = [AA3[target[i]] for i in range(lo, hi + 1)]
                # count survivors with target position below lo
                anchor = sum(1 for _, q in survivors if q < lo)
                rec = {"anchor_chain_index": 0, "anchor_residue_index": anchor,
                       "target_positions_1based": [lo + 1, hi + 1],
                       "sequence": aa3, "oneletter": target[lo:hi + 1]}
                if lo < covered_q[0] or hi > covered_q[-1]:
                    terminal_lo.append(rec)
                else:
                    insertions.append(rec)

            instructions = {
                "job": tag, "state": state, "backbone": bb_name,
                "source_cif": str(cif), "source_chain": wanted_chain,
                "backbone_pdb": str(pdb_path),
                "target_fasta": str(BASE / "work/active_state/trimmed_fasta" / f"{tag}.fasta"),
                "target_len": len(target),
                "surviving_residues": len(survivors),
                "target_coverage_1based": [covered_q[0] + 1, covered_q[-1] + 1],
                "mutations": mutations,
                "insertions": insertions,
                "terminal_gaps_not_modelled": terminal_lo,
                "backbone_deletions_0based": r_gaps,
            }
            (jobdir / "instructions.json").write_text(
                json.dumps(instructions, indent=2) + "\n")
            manifest.append({
                "job": tag, "state": state, "backbone": bb_name,
                "surviving": len(survivors),
                "coverage": instructions["target_coverage_1based"],
                "n_mutations": len(mutations), "n_insertions": len(insertions),
                "n_inserted_residues": sum(len(x["sequence"]) for x in insertions),
                "terminal_gaps": len(terminal_lo),
            })
            print(f"{state:9s} {tag:28s} bb={bb_name} keep={len(survivors):3d} "
                  f"cov={instructions['target_coverage_1based']} mut={len(mutations):2d} "
                  f"ins={len(insertions)}({sum(len(x['sequence']) for x in insertions)} aa) "
                  f"term_gaps={len(terminal_lo)}")
    (OUT / "stage_a_manifest.json").write_text(
        json.dump and json.dumps(manifest, indent=2) + "\n")
    print("wrote", OUT / "stage_a_manifest.json")


if __name__ == "__main__":
    main()
