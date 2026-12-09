#!/usr/bin/env python3
"""Preliminary WHAM PMF and histogram-overlap analysis for R180A replica_03."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

TEMPERATURE_K = 310.0
KB_KJ_MOL_K = 0.008314462618
BETA = 1.0 / (KB_KJ_MOL_K * TEMPERATURE_K)
KAPPA_KJ_MOL_NM2 = 2000.0
CENTERS_NM = np.array([1.531, 1.581, 1.631, 1.681, 1.731])
ROOT = Path("/anew-vepfs/home/yipingyu/code/project/selectivity/work/single_system_pilot/comparative_cv_pmf_20261207")
WINDOWS = [
    ROOT / "full_comparative_cv_pmf_v1_parallel/r180a/replica_03" / f"window_{index:03d}"
    for index in range(4)
] + [ROOT / "ntomp12_missing_retry/r180a/replica_03/window_004"]
OUT = ROOT / "analysis_r180a_replica03_pmf"


def read_colvar(path: Path) -> np.ndarray:
    values = []
    for line in path.read_text().splitlines():
        if line and not line.startswith("#"):
            fields = line.split()
            values.append(float(fields[1]))
    array = np.asarray(values, dtype=float)
    if len(array) < 4000 or not np.isfinite(array).all():
        raise ValueError(f"Invalid COLVAR: {path}")
    return array


def wham(histograms: np.ndarray, bias: np.ndarray, counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Solve binned WHAM self-consistency equations in numerically stable form."""
    free_energy = np.zeros(len(counts))
    probability = np.full(histograms.shape[1], 1.0 / histograms.shape[1])
    for _ in range(100000):
        denominator = np.sum(counts[:, None] * np.exp(BETA * (free_energy[:, None] - bias)), axis=0)
        new_probability = histograms.sum(axis=0) / denominator
        new_probability /= new_probability.sum()
        new_free_energy = -np.log(np.sum(new_probability[None, :] * np.exp(-BETA * bias), axis=1)) / BETA
        new_free_energy -= new_free_energy[0]
        if np.max(np.abs(new_free_energy - free_energy)) < 1e-10:
            return new_probability, new_free_energy
        probability, free_energy = new_probability, new_free_energy
    raise RuntimeError("WHAM did not converge")


def overlap_coefficient(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.minimum(left, right).sum())


def main() -> None:
    OUT.mkdir(exist_ok=True)
    series = [read_colvar(window / "production_COLVAR") for window in WINDOWS]
    low = min(values.min() for values in series) - 0.005
    high = max(values.max() for values in series) + 0.005
    edges = np.linspace(low, high, 241)
    midpoints = (edges[:-1] + edges[1:]) / 2
    histograms = np.asarray([np.histogram(values, bins=edges)[0] for values in series], dtype=float)
    probabilities = histograms / histograms.sum(axis=1, keepdims=True)
    bias = 0.5 * KAPPA_KJ_MOL_NM2 * (midpoints[None, :] - CENTERS_NM[:, None]) ** 2
    pmf_probability, offsets = wham(histograms, bias, np.asarray([len(values) for values in series]))
    pmf = np.full_like(pmf_probability, np.nan)
    sampled = pmf_probability > 0
    pmf[sampled] = -np.log(pmf_probability[sampled]) / BETA
    pmf -= np.nanmin(pmf)
    overlap = np.asarray([[overlap_coefficient(a, b) for b in probabilities] for a in probabilities])

    np.savetxt(OUT / "r180a_replica03_pmf_wham.csv", np.column_stack([midpoints, pmf_probability, pmf, histograms.sum(axis=0)]), delimiter=",", header="cv_nm,unbiased_probability,pmf_kj_mol,total_counts", comments="")
    np.savetxt(OUT / "r180a_replica03_histogram_overlap.csv", overlap, delimiter=",", header=",".join(f"window_{i:03d}" for i in range(5)), comments="")

    window_stats = []
    for index, values in enumerate(series):
        window_stats.append({
            "window": f"window_{index:03d}", "center_nm": float(CENTERS_NM[index]),
            "source": str(WINDOWS[index]), "n_frames": int(len(values)),
            "time_start_ps": 0.0, "time_end_ps": float((len(values) - 1)),
            "cv_mean_nm": float(values.mean()), "cv_sd_nm": float(values.std(ddof=1)),
            "cv_min_nm": float(values.min()), "cv_max_nm": float(values.max()),
        })
    report = {
        "analysis": "preliminary single-replica binned WHAM PMF and histogram overlap",
        "system": "FFAR2 R180A, C2 acetate-bound, replica_03",
        "not_convergence_qualified": True,
        "temperature_k": TEMPERATURE_K, "kappa_kj_mol_nm2": KAPPA_KJ_MOL_NM2,
        "centers_nm": CENTERS_NM.tolist(), "n_bins": int(len(midpoints)),
        "cv_analysis_range_nm": [float(low), float(high)],
        "wham_window_free_energy_offsets_kj_mol": offsets.tolist(),
        "adjacent_histogram_overlap_coefficients": [float(overlap[i, i + 1]) for i in range(4)],
        "minimum_adjacent_overlap": float(min(overlap[i, i + 1] for i in range(4))),
        "window_statistics": window_stats,
        "outputs": {"pmf_csv": "r180a_replica03_pmf_wham.csv", "overlap_csv": "r180a_replica03_histogram_overlap.csv", "figure": "r180a_replica03_pmf_overlap.png"},
    }
    (OUT / "r180a_replica03_pmf_overlap_report.json").write_text(json.dumps(report, indent=2) + "\n")

    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    for index, probability in enumerate(probabilities):
        ax.plot(midpoints, probability / (edges[1] - edges[0]), color=colors[index], lw=1.7, label=f"{CENTERS_NM[index]:.3f} nm")
        ax.axvline(CENTERS_NM[index], color=colors[index], lw=0.7, alpha=0.35)
    ax.set(xlabel="Shared CV: Tyr100–TM6 distance (nm)", ylabel="Biased probability density (nm$^{-1}$)", title="Umbrella-window histograms")
    ax.legend(title="Restraint center", frameon=False, fontsize=8, title_fontsize=8, ncol=2)
    ax.grid(axis="y", alpha=0.22)
    inset = ax.inset_axes([0.56, 0.52, 0.40, 0.41])
    inset.plot(midpoints[sampled], pmf[sampled], color="#2a78d6", lw=2)
    inset.set(title="WHAM PMF", xlabel="CV (nm)", ylabel="kJ mol$^{-1}$")
    inset.tick_params(labelsize=7)
    inset.grid(alpha=0.2)

    matrix = axes[1].imshow(overlap, vmin=0, vmax=1, cmap="Blues")
    axes[1].set(xticks=range(5), yticks=range(5), xticklabels=[f"{x:.3f}" for x in CENTERS_NM], yticklabels=[f"{x:.3f}" for x in CENTERS_NM], xlabel="Window center (nm)", ylabel="Window center (nm)", title="Histogram overlap coefficient")
    for row in range(5):
        for column in range(5):
            axes[1].text(column, row, f"{overlap[row, column]:.2f}", ha="center", va="center", color="white" if overlap[row, column] > 0.55 else "#0b0b0b", fontsize=9)
    fig.colorbar(matrix, ax=axes[1], label="∫ min(pᵢ, pⱼ) dCV")
    fig.suptitle("FFAR2 R180A · replica_03 · preliminary single-replica umbrella analysis", x=0.43, fontsize=13, fontweight="bold")
    fig.text(0.5, 0.01, "20 ns/window production; this is not a convergence-qualified PMF or a WT–R180A ΔΔG estimate.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig(OUT / "r180a_replica03_pmf_overlap.png", dpi=240, bbox_inches="tight")


if __name__ == "__main__":
    main()
