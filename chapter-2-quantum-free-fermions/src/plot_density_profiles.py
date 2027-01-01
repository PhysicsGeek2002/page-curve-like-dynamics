"""Generate Chapter 2 exact and hydrodynamic density profiles.

The microscopic profiles are obtained from the occupied single-particle orbitals
of the finite tight-binding Hamiltonian.  The hydrodynamic profiles use the
Euler-scale quasiparticle occupation function and the defect scattering data.

Run:
    python plot_density_profiles.py

Outputs are written to ../figures/generated/.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from threadpoolctl import threadpool_limits

from free_fermion_core import (
    FreeFermionParameters,
    diagonalize_defect,
)
from free_fermion_hydrodynamics import FreeFermionHydrodynamics


PARAMETERS = FreeFermionParameters(
    subsystem_size=80,
    reservoir_size=4096,
    hopping=0.5,
    defect_ratio=0.8,
)
TIMES = (40, 80, 120, 160, 200, 300)
POSITIONS = np.arange(-100, 401, dtype=float)
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "density-profiles" / "figures" / "generated"


def exact_density_profile(
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    params: FreeFermionParameters,
    positions: np.ndarray,
    time: float,
) -> np.ndarray:
    """Compute exact site densities from the initially occupied orbitals.

    The initial state occupies the first N sites.  If V diagonalizes the
    single-particle Hamiltonian, the amplitude matrix from initially occupied
    sites to requested positions is

        A(t) = V_rows diag(exp(i E t)) V_occ^dagger.

    The density at each requested site is the sum of squared orbital amplitudes.
    Positions outside the finite chain are assigned zero density.
    """
    N = params.subsystem_size
    positions = np.asarray(positions, dtype=float)
    site_indices = np.rint(positions + N - 1).astype(int)
    on_lattice = np.isclose(positions + N - 1, site_indices)
    valid = on_lattice & (site_indices >= 0) & (site_indices < params.total_size)

    density = np.zeros(positions.size, dtype=float)
    if not np.any(valid):
        return density

    rows = eigenvectors[site_indices[valid], :]
    initially_occupied_site_rows = eigenvectors[:N, :]
    phase = np.exp(1j * eigenvalues * time)
    amplitudes = (rows * phase) @ initially_occupied_site_rows.conj().T
    density[valid] = np.sum(np.abs(amplitudes) ** 2, axis=1).real
    return density


def plot_one_defect(defect: str) -> None:
    eigenvalues, eigenvectors = diagonalize_defect(defect, PARAMETERS)
    hydro = FreeFermionHydrodynamics(
        defect, PARAMETERS, momentum_points=2048
    )

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5), sharey=True)
    for time in TIMES:
        exact = exact_density_profile(
            eigenvalues, eigenvectors, PARAMETERS, POSITIONS, float(time)
        )
        hydrodynamic = hydro.density_grid(POSITIONS, float(time))
        axes[0].plot(POSITIONS, exact, linewidth=1.7, label=f"t = {time}")
        axes[1].plot(
            POSITIONS, hydrodynamic, linewidth=1.7, label=f"t = {time}"
        )

    axes[0].set_title("Exact microscopic density")
    axes[1].set_title("Hydrodynamic prediction")
    for ax in axes:
        ax.axvline(0.0, color="black", linestyle=":", linewidth=0.9)
        ax.set_xlabel("Position x")
        ax.grid(True, alpha=0.2)
    axes[0].set_ylabel(r"Density $\rho(x,t)$")
    axes[1].legend(ncol=2, fontsize=8, frameon=False)
    fig.suptitle(f"Density profiles — {defect.capitalize()} defect")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"{defect}_density_profiles.pdf")
    fig.savefig(OUTPUT_DIR / f"{defect}_density_profiles.png", dpi=220)
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        for defect in ("conformal", "hopping", "density"):
            print(f"Generating {defect} density profiles...", flush=True)
            plot_one_defect(defect)


if __name__ == "__main__":
    main()
