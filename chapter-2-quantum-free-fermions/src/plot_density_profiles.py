"""Generate exact and GHD density profiles for the three Chapter 2 defects."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from threadpoolctl import threadpool_limits

from free_fermion_core import FreeFermionParameters, diagonalize_defect
from free_fermion_hydrodynamics import FreeFermionHydrodynamics

PARAMS = FreeFermionParameters(80, 4096, 0.5, 0.8)
TIMES = (40, 80, 120, 160, 200, 300)
POSITIONS = np.arange(-100, 401, dtype=float)
OUT = Path(__file__).resolve().parents[1] / "density-profiles" / "figures" / "generated"


def exact_density(
    energies: np.ndarray,
    vectors: np.ndarray,
    params: FreeFermionParameters,
    positions: np.ndarray,
    time: float,
) -> np.ndarray:
    """Compute site densities from the initially occupied single-particle orbitals."""
    N = params.subsystem_size
    idx = np.rint(positions + N - 1).astype(int)
    on_lattice = np.isclose(positions + N - 1, idx)
    valid = on_lattice & (idx >= 0) & (idx < params.total_size)
    density = np.zeros(positions.size)
    if np.any(valid):
        rows = vectors[idx[valid], :]
        occupied_rows = vectors[:N, :]
        phase = np.exp(1j * energies * time)
        amplitudes = (rows * phase) @ occupied_rows.conj().T
        density[valid] = np.sum(np.abs(amplitudes)**2, axis=1).real
    return density


def plot_one(defect: str) -> None:
    energies, vectors = diagonalize_defect(defect, PARAMS)
    hydro = FreeFermionHydrodynamics(defect, PARAMS, momentum_points=2048)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for t in TIMES:
        exact = exact_density(energies, vectors, PARAMS, POSITIONS, float(t))
        ghd = hydro.density_grid(POSITIONS, float(t))
        axes[0].plot(POSITIONS, exact, label=f"t = {t}")
        axes[1].plot(POSITIONS, ghd, label=f"t = {t}")
    axes[0].set_title("Exact microscopic density")
    axes[1].set_title("Hydrodynamic prediction")
    for ax in axes:
        ax.axvline(0, color="black", linestyle=":", linewidth=0.9)
        ax.set_xlabel("Position x")
        ax.grid(True, alpha=0.2)
    axes[0].set_ylabel(r"Density $\rho(x,t)$")
    axes[1].legend(ncol=2, fontsize=8, frameon=False)
    fig.suptitle(f"Density profiles — {defect.capitalize()} defect")
    fig.tight_layout()
    fig.savefig(OUT / f"{defect}_density_profiles.pdf")
    fig.savefig(OUT / f"{defect}_density_profiles.jpg", dpi=130)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=4):
        for defect in ("conformal", "hopping", "density"):
            print(f"Generating {defect} density profiles...", flush=True)
            plot_one(defect)


if __name__ == "__main__":
    main()
