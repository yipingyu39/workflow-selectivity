#!/usr/bin/env python3
"""Read-only inventory of downloaded (untrusted) RCSB mmCIF files.

Run with an isolated interpreter (python -I), passing CIF paths as arguments.
Prints entity/chain metadata, polymer lengths and audit-revision dates so the
mini-Gs alpha chain can be chosen and extracted without trusting file contents
implicitly.
"""
from __future__ import annotations

import sys

import gemmi


def main(paths: list[str]) -> int:
    for path in paths:
        st = gemmi.read_structure(path)
        print("=" * 72)
        print(path.split("/")[-1], "block=", st.name)
        # Older gemmi exposes the mmCIF header dict as Structure.info rather than
        # a .metadata object; pull the dates defensively.
        info = getattr(st, "info", None)

        def lookup(substr: str):
            if info is None:
                return None
            for key in info.keys():
                if substr in key:
                    return info[key]
            return None

        revision = lookup("revision_date")
        deposition = lookup("recvd_initial_deposition_date")
        print("revision_date:", revision, "deposition_date:", deposition)
        model = st[0]
        for ch in model:
            ent = st.get_entity(ch.name)
            etype = ent.entity_type if ent else "?"
            # Older gemmi lacks Residue.kind/gemmi.is_aa; het_flag 'A' = amino acid.
            aa = [r.name for r in ch if getattr(r, "het_flag", "") == "A"]
            seq = ch.get_polymer().extract_sequence()
            print(
                f"  chain={ch.name!r} type={etype} AA_residues={len(aa)} "
                f"polymer_len={len(seq)} subchains={list(ch.subchains())}"
            )
            print(f"    first={aa[:4]} last={aa[-4:]}")
            if ent is not None:
                print(f"    entity_name={ent.name!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
