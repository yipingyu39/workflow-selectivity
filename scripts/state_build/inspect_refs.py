#!/usr/bin/env python3
"""Inventory chains of downloaded RCSB reference structures.

Read-only inspection: chain spans, sequence length, first/last residues,
and entity names taken from the mmCIF entity table.
"""
import sys
import gemmi

REF_DIR = "/anew-vepfs/home/yipingyu/code/project/selectivity/work/active_state/rcsb"


def entity_names(path):
    doc = gemmi.cif.read(path)
    block = doc.sole_block()
    table = block.find(["_entity.", "id", "_entity.", "type", "_entity.", "pdbx_description"])
    return {row[0]: (row[1], row[2]) for row in table}


def main(pdbs):
    for pdb in pdbs:
        path = f"{REF_DIR}/{pdb}.cif"
        st = gemmi.read_structure(path)
        names = entity_names(path)
        print(f"=== {pdb} ===")
        for ch in st[0]:
            poly = ch.get_polymer()
            if poly.length() == 0:
                continue
            seq = poly.extract_sequence()
            first, last = poly[0].seqid.num, poly[-1].seqid.num
            sub = poly.subchain_id()
            ent_type, ent_name = names.get(sub, ("?", "?"))
            print(
                f" chain {ch.name}: nres={len(seq):4d} span=({first},{last})"
                f" subchain={sub} type={ent_type} entity={ent_name[:60]}"
            )
            print(f"   N: {seq[:12]}  C: {seq[-12:]}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["9CM7", "8JEI", "9JKS"])
