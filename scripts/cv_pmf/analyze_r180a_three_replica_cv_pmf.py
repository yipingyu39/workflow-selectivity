#!/usr/bin/env python3
"""R180A three-replica umbrella PMF: WHAM, overlap, block convergence, and basin sensitivity."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/anew-vepfs/home/yipingyu/code/project/selectivity/work/single_system_pilot/comparative_cv_pmf_20261207")
OUT = ROOT / "analysis_r180a_three_replica_cv_pmf"
CENTERS = np.array([1.531, 1.581, 1.631, 1.681, 1.731])
KAPPA, TEMP, KB = 2000.0, 310.0, 0.008314462618
BETA = 1.0 / (KB * TEMP)
COLORS = ("#2a78d6", "#eb6834", "#1baf7a")


def window_path(replica: int, ordinal: int) -> Path:
    roots = ("full_comparative_cv_pmf_v1_parallel", "ntomp12_missing_retry", "ntomp12_killed_retry")
    hits = []
    for root in roots:
        p = ROOT / root / "r180a" / f"replica_{replica:02d}" / f"window_{ordinal:03d}"
        try:
            if json.loads((p / "task_qc.json").read_text()).get("status") == "passed": hits.append(p)
        except FileNotFoundError: pass
    if len(hits) != 1: raise RuntimeError(f"ambiguous/missing r{replica} w{ordinal}: {hits}")
    return hits[0]


def read_colvar(path: Path) -> np.ndarray:
    rows = [[float(x) for x in line.split()] for line in path.read_text().splitlines() if line and not line.startswith("#")]
    array = np.asarray(rows, dtype=float)
    assert len(array) >= 4000 and np.isfinite(array).all()
    return array[:, 1]


def wham(histograms: np.ndarray, bias: np.ndarray, counts: np.ndarray) -> np.ndarray:
    offsets = np.zeros(len(counts))
    p = np.full(histograms.shape[1], 1 / histograms.shape[1])
    for _ in range(100000):
        denom = np.sum(counts[:, None] * np.exp(BETA * (offsets[:, None] - bias)), axis=0)
        newp = histograms.sum(axis=0) / denom; newp /= newp.sum()
        newoffset = -np.log(np.sum(newp[None, :] * np.exp(-BETA * bias), axis=1)) / BETA; newoffset -= newoffset[0]
        if np.max(np.abs(newoffset - offsets)) < 1e-10: return newp
        p, offsets = newp, newoffset
    raise RuntimeError("WHAM did not converge")


def pmf_for(data: list[np.ndarray], edges: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hist = np.asarray([np.histogram(x, edges)[0] for x in data], float)
    centers = (edges[1:] + edges[:-1]) / 2
    bias = .5 * KAPPA * (centers[None, :] - CENTERS[:, None])**2
    p = wham(hist, bias, np.asarray([len(x) for x in data]))
    pmf = np.full_like(p, np.nan); okay = p > 0
    pmf[okay] = -np.log(p[okay]) / BETA; pmf -= np.nanmin(pmf)
    probability = hist / hist.sum(axis=1, keepdims=True)
    return centers, pmf, probability


def state_delta(x: np.ndarray, pmf: np.ndarray, boundary: float) -> float | None:
    finite = np.isfinite(pmf)
    weight = np.zeros_like(pmf)
    weight[finite] = np.exp(-BETA * pmf[finite])
    low = weight[(x < boundary) & finite].sum()
    high = weight[(x >= boundary) & finite].sum()
    return None if low <= 0 or high <= 0 else float(-np.log(high / low) / BETA)  # G_high - G_low


def main() -> None:
    OUT.mkdir(exist_ok=True)
    sources = {f"replica_{r:02d}": [window_path(r, w) for w in range(5)] for r in range(1, 4)}
    raw = {rep: [read_colvar(p / "production_COLVAR") for p in windows] for rep, windows in sources.items()}
    lower = min(x.min() for values in raw.values() for x in values) - .005
    upper = max(x.max() for values in raw.values() for x in values) + .005
    edges = np.linspace(lower, upper, 241)
    x = (edges[1:] + edges[:-1]) / 2
    result = {}
    for rep, values in raw.items():
        center, full_pmf, probabilities = pmf_for(values, edges)
        first = pmf_for([v[:len(v)//2] for v in values], edges)[1]
        second = pmf_for([v[len(v)//2:] for v in values], edges)[1]
        overlap = np.minimum(probabilities[:, None, :], probabilities[None, :, :]).sum(axis=2)
        result[rep] = {"pmf": full_pmf, "first_half_pmf": first, "second_half_pmf": second, "overlap": overlap, "probabilities": probabilities}
        np.savetxt(OUT / f"{rep}_pmf.csv", np.column_stack([x, full_pmf, first, second]), delimiter=",", header="cv_nm,full_pmf_kj_mol,first10ns_pmf_kj_mol,last10ns_pmf_kj_mol", comments="")
        np.savetxt(OUT / f"{rep}_overlap.csv", overlap, delimiter=",", header=",".join(f"{c:.3f}" for c in CENTERS), comments="")
    stack = np.asarray([result[rep]["pmf"] for rep in result]); consensus = np.nanmean(stack, axis=0); consensus -= np.nanmin(consensus)
    replica_sd = np.full_like(consensus, np.nan)
    observed = np.isfinite(stack).sum(axis=0)
    valid_sd = observed >= 2
    replica_sd[valid_sd] = np.nanstd(stack[:, valid_sd], axis=0, ddof=1)
    np.savetxt(OUT / "r180a_replica_pmf_consensus.csv", np.column_stack([x, consensus, replica_sd]), delimiter=",", header="cv_nm,mean_replica_pmf_kj_mol,replica_sd_kj_mol", comments="")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.3), gridspec_kw={"width_ratios": [1.35, 1]})
    for color, rep in zip(COLORS, result): axes[0].plot(x, result[rep]["pmf"], color=color, lw=1.8, label=rep)
    axes[0].plot(x, consensus, color="#0b0b0b", lw=2.2, ls="--", label="replica mean")
    axes[0].set(title="Independent-replica WHAM PMFs", xlabel="Shared TM6 CV (nm)", ylabel="PMF (kJ mol$^{-1}$)")
    axes[0].grid(alpha=.22); axes[0].legend(frameon=False)
    im = axes[1].imshow(replica_sd[None,:], aspect="auto", cmap="Blues")
    axes[1].set(title="Replica PMF spread", yticks=[], xlabel="Shared TM6 CV (nm)")
    ticks=np.linspace(0,len(x)-1,6,dtype=int); axes[1].set_xticks(ticks, [f"{x[t]:.2f}" for t in ticks])
    fig.colorbar(im, ax=axes[1], label="SD (kJ mol$^{-1}$)")
    fig.suptitle("FFAR2 R180A · 3 × 20 ns umbrella replicas", fontweight="bold"); fig.tight_layout(); fig.savefig(OUT / "r180a_replica_pmf_consistency.png", dpi=230); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), sharey=True)
    for ax, color, rep in zip(axes, COLORS, result):
        ax.plot(x, result[rep]["first_half_pmf"], color=color, alpha=.45, lw=1.5, label="first 10 ns")
        ax.plot(x, result[rep]["second_half_pmf"], color=color, lw=2, label="last 10 ns")
        ax.set(title=rep, xlabel="Shared TM6 CV (nm)"); ax.grid(alpha=.22)
    axes[0].set_ylabel("PMF (kJ mol$^{-1}$)"); axes[-1].legend(frameon=False, fontsize=8)
    fig.suptitle("Within-replica block PMF comparison", fontweight="bold"); fig.tight_layout(); fig.savefig(OUT / "r180a_block_pmf_convergence.png", dpi=230); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14,4.2))
    for ax, rep in zip(axes, result):
        overlap=result[rep]["overlap"]; im=ax.imshow(overlap,vmin=0,vmax=1,cmap="Blues")
        ax.set(title=rep, xticks=range(5), yticks=range(5), xticklabels=[f"{c:.3f}" for c in CENTERS], yticklabels=[f"{c:.3f}" for c in CENTERS], xlabel="center (nm)", ylabel="center (nm)")
        for i in range(5):
            for j in range(5): ax.text(j,i,f"{overlap[i,j]:.2f}",ha="center",va="center",fontsize=8,color="white" if overlap[i,j]>.55 else "#0b0b0b")
    fig.colorbar(im,ax=axes,label="histogram overlap coefficient"); fig.suptitle("Umbrella histogram overlap",fontweight="bold");fig.tight_layout();fig.savefig(OUT / "r180a_overlap_matrices.png",dpi=230);plt.close(fig)

    boundaries = (1.600, 1.625, 1.650, 1.675)
    sensitivity={rep:{f"{b:.3f}":state_delta(x,data['pmf'],b) for b in boundaries} for rep,data in result.items()}
    report={"scope":"R180A-only preliminary three-replica umbrella analysis; WT incomplete, so no comparative DeltaDeltaG", "method":{"wham":"binned WHAM", "temperature_K":TEMP,"kappa_kj_mol_nm2":KAPPA,"bins":240,"production_ns_per_window":20},"sources":{k:[str(p) for p in v] for k,v in sources.items()},"adjacent_histogram_overlap":{rep:[float(data['overlap'][i,i+1]) for i in range(4)] for rep,data in result.items()},"basin_boundary_sensitivity":{"definition":"G(CV >= boundary) - G(CV < boundary), preliminary coordinate partition only", "kJ_mol":sensitivity},"limitations":["Block-PMF agreement and replica spread are diagnostic evidence, not a full convergence proof.","No orthogonal receptor-state classifier has yet been calculated/reweighted.","WT lacks complete replicas; do not calculate R180A-vs-WT DeltaDeltaG."]}
    (OUT / "r180a_three_replica_pmf_report.json").write_text(json.dumps(report,indent=2)+"\n")

if __name__ == '__main__': main()
