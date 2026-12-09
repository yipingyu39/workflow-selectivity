#!/usr/bin/env python3
"""Three-replica cMD structural stability and ligand-interaction analysis."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import MDAnalysis as mda
import matplotlib.pyplot as plt
import numpy as np
from MDAnalysis.analysis import align
from MDAnalysis.analysis.hydrogenbonds.hbond_analysis import HydrogenBondAnalysis
from MDAnalysis.lib.distances import distance_array

ROOT = Path("/anew-vepfs/home/yipingyu/code/project/selectivity/work/single_system_pilot/production_20261201/cmd")
OUT = ROOT / "analysis_report"
REPLICAS = ("replica_01", "replica_02", "replica_03")
COLORS = ("#2a78d6", "#eb6834", "#1baf7a")
CONTACT_CUTOFF_A = 4.5


def residue_label(atom) -> str:
    return f"{atom.resname}{atom.resid}"


def analyze_replica(replica: str) -> dict:
    directory = ROOT / replica
    universe = mda.Universe(directory / "production_20ns.tpr", directory / "production_20ns.xtc")
    reference = mda.Universe(directory / "production_20ns.tpr", directory / "production_20ns.xtc")
    reference.trajectory[0]
    protein_backbone = universe.select_atoms("protein and backbone")
    reference_backbone = reference.select_atoms("protein and backbone")
    ligand_heavy = universe.select_atoms("resname LIG and not name H*")
    reference_ligand_heavy = reference.select_atoms("resname LIG and not name H*")
    protein_heavy = universe.select_atoms("protein and not name H*")

    hbond = HydrogenBondAnalysis(
        universe,
        donors_sel="(protein and not resname LIG) or resname LIG",
        hydrogens_sel="(protein and not resname LIG and name H*) or (resname LIG and name H*)",
        acceptors_sel="(protein and not resname LIG) or resname LIG",
        d_a_cutoff=3.5,
        d_h_a_angle_cutoff=150,
        update_selections=False,
    )
    hbond.run()
    hbond_rows = hbond.results.hbonds
    hbond_by_frame: defaultdict[int, list[np.ndarray]] = defaultdict(list)
    for row in hbond_rows:
        donor, acceptor = universe.atoms[int(row[1])], universe.atoms[int(row[3])]
        if (donor.resname == "LIG") != (acceptor.resname == "LIG"):
            hbond_by_frame[int(row[0])].append(row)

    time_ns, receptor_rmsd, ligand_rmsd, contacts, hbonds = [], [], [], [], []
    contact_residue_counts: Counter[str] = Counter()
    hbond_pair_counts: Counter[str] = Counter()
    for frame_index, ts in enumerate(universe.trajectory):
        align.alignto(universe, reference, select="protein and backbone")
        backbone_delta = protein_backbone.positions - reference_backbone.positions
        receptor_rmsd.append(float(np.sqrt(np.mean(np.sum(backbone_delta * backbone_delta, axis=1))) / 10.0))
        ligand_delta = ligand_heavy.positions - reference_ligand_heavy.positions
        ligand_rmsd.append(float(np.sqrt(np.mean(np.sum(ligand_delta * ligand_delta, axis=1))) / 10.0))
        distances = distance_array(protein_heavy.positions, ligand_heavy.positions, box=universe.dimensions)
        interacting = protein_heavy[np.any(distances <= CONTACT_CUTOFF_A, axis=1)]
        labels = {residue_label(atom) for atom in interacting}
        contacts.append(len(labels))
        contact_residue_counts.update(labels)
        rows = hbond_by_frame.get(frame_index, [])
        hbonds.append(len(rows))
        # A residue can form multiple atom-level H-bonds in one frame. Record a
        # residue pair once per frame so the reported metric is true frame occupancy.
        frame_pairs = set()
        for row in rows:
            donor, acceptor = universe.atoms[int(row[1])], universe.atoms[int(row[3])]
            partner = acceptor if donor.resname == "LIG" else donor
            direction = "LIG→protein" if donor.resname == "LIG" else "protein→LIG"
            frame_pairs.add(f"{direction}: {residue_label(partner)}")
        hbond_pair_counts.update(frame_pairs)
        time_ns.append(ts.time / 1000.0)

    frames = len(time_ns)
    return {
        "time_ns": np.asarray(time_ns), "receptor_rmsd_nm": np.asarray(receptor_rmsd),
        "ligand_rmsd_nm": np.asarray(ligand_rmsd), "contact_residues": np.asarray(contacts),
        "hbond_count": np.asarray(hbonds),
        "contact_occupancy": {key: value / frames for key, value in contact_residue_counts.items()},
        "hbond_occupancy": {key: value / frames for key, value in hbond_pair_counts.items()},
    }


def draw_series(results: dict[str, dict]) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 7.0), sharex=True)
    for color, replica in zip(COLORS, REPLICAS):
        data = results[replica]
        axes[0].plot(data["time_ns"], data["receptor_rmsd_nm"], color=color, lw=1.3, label=replica)
        axes[1].plot(data["time_ns"], data["ligand_rmsd_nm"], color=color, lw=1.3, label=replica)
    axes[0].set(title="Receptor backbone RMSD", ylabel="RMSD (nm)")
    axes[1].set(title="Receptor-aligned C2 acetate heavy-atom RMSD", xlabel="Production time (ns)", ylabel="RMSD (nm)")
    for axis in axes:
        axis.grid(axis="y", alpha=.22); axis.legend(frameon=False, ncol=3)
    fig.suptitle("FFAR2–C2 cMD · structural stability across three 20 ns replicas", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "rmsd_timeseries.png", dpi=220)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(10.5, 7.0), sharex=True)
    for color, replica in zip(COLORS, REPLICAS):
        data = results[replica]
        axes[0].plot(data["time_ns"], data["contact_residues"], color=color, lw=1.15, label=replica)
        axes[1].plot(data["time_ns"], data["hbond_count"], color=color, lw=1.15, label=replica)
    axes[0].set(title="Ligand-contacting receptor residues (heavy atoms ≤ 4.5 Å)", ylabel="Residue count")
    axes[1].set(title="Direct ligand–receptor hydrogen bonds (D–A ≤ 3.5 Å; angle ≥ 150°)", xlabel="Production time (ns)", ylabel="H-bond count")
    for axis in axes:
        axis.grid(axis="y", alpha=.22); axis.legend(frameon=False, ncol=3)
    fig.suptitle("FFAR2–C2 cMD · ligand interaction persistence", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "ligand_interaction_timeseries.png", dpi=220)
    plt.close(fig)


def draw_occupancy(results: dict[str, dict]) -> None:
    totals: Counter[str] = Counter()
    for data in results.values():
        totals.update(data["contact_occupancy"])
    labels = [name for name, _ in totals.most_common(12)]
    y = np.arange(len(labels)); height = .23
    fig, ax = plt.subplots(figsize=(10.5, 6.5))
    for offset, color, replica in zip((-height, 0, height), COLORS, REPLICAS):
        values = [100 * results[replica]["contact_occupancy"].get(label, 0.0) for label in labels]
        ax.barh(y + offset, values, height=height, color=color, label=replica)
    ax.set(yticks=y, yticklabels=labels, xlabel="Frame occupancy (%)", title="Most persistent ligand-contacting receptor residues")
    ax.invert_yaxis(); ax.legend(frameon=False, ncol=3); ax.grid(axis="x", alpha=.22)
    fig.tight_layout(); fig.savefig(OUT / "ligand_contact_occupancy.png", dpi=220); plt.close(fig)

    pairs: Counter[str] = Counter()
    for data in results.values(): pairs.update(data["hbond_occupancy"])
    labels = [name for name, _ in pairs.most_common(10)]
    if not labels: return
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    for offset, color, replica in zip((-height, 0, height), COLORS, REPLICAS):
        values = [100 * results[replica]["hbond_occupancy"].get(label, 0.0) for label in labels]
        ax.barh(y + offset, values, height=height, color=color, label=replica)
    ax.set(yticks=y, yticklabels=labels, xlabel="Frame occupancy (%)", title="Most persistent direct ligand–receptor hydrogen bonds")
    ax.invert_yaxis(); ax.legend(frameon=False, ncol=3); ax.grid(axis="x", alpha=.22)
    fig.tight_layout(); fig.savefig(OUT / "ligand_hbond_occupancy.png", dpi=220); plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    results = {replica: analyze_replica(replica) for replica in REPLICAS}
    draw_series(results); draw_occupancy(results)
    summary = {"scope": "three-replica 20 ns cMD trajectory analysis; descriptive only, not a binding free-energy calculation", "criteria": {"receptor_rmsd": "protein backbone aligned to frame 0", "ligand_rmsd": "C2 acetate heavy atoms after protein-backbone alignment to frame 0", "contact": "protein residue with any heavy atom ≤4.5 Å from ligand heavy atom", "hydrogen_bond": "direct protein–ligand D–A ≤3.5 Å and D–H–A angle ≥150°"}, "replicas": {}}
    for replica, data in results.items():
        summary["replicas"][replica] = {"receptor_backbone_rmsd_nm": {"mean": float(data["receptor_rmsd_nm"].mean()), "max": float(data["receptor_rmsd_nm"].max())}, "receptor_aligned_ligand_rmsd_nm": {"mean": float(data["ligand_rmsd_nm"].mean()), "max": float(data["ligand_rmsd_nm"].max())}, "contact_residue_count": {"mean": float(data["contact_residues"].mean())}, "direct_hbond_count": {"mean": float(data["hbond_count"].mean())}, "contact_occupancy": data["contact_occupancy"], "hbond_occupancy": data["hbond_occupancy"]}
    (OUT / "cmd20_analysis_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
