#!/usr/bin/env python3
"""Extract the shared Gi heterotrimer construct sequences from local RCSB CIFs.

GNAI1 (engineered Ras-domain construct) is taken from 8J21 chain C (the longer
of the two near-identical constructs). GNB1 and GNG2 sequences are identical
between 8J24 and 8J21; taken from 8J21 chains A and E.
"""
import gemmi

OUT = "/anew-vepfs/home/yipingyu/code/project/selectivity/work/active_state/g_protein"
SRC = "/anew-vepfs/home/yipingyu/code/project/selectivity/work/downloads/8J21/8J21.cif"

CHAINS = {
    "GNAI1_construct": "C",
    "GNB1": "A",
    "GNG2_construct": "E",
}

st = gemmi.read_structure(SRC)
for name, chain_id in CHAINS.items():
    chain = st[0][chain_id]
    poly = chain.get_polymer()
    seq = poly.make_one_letter_sequence()
    span = (poly[0].seqid.num, poly[-1].seqid.num)
    with open(f"{OUT}/{name}.fasta", "w") as fh:
        fh.write(f"> {name} source=8J21 chain={chain_id} auth_span={span[0]}-{span[1]} len={len(seq)}\n")
        for i in range(0, len(seq), 60):
            fh.write(seq[i:i + 60] + "\n")
    print(name, chain_id, len(seq), span)
