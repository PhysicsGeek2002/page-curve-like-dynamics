"""Compare exact, continuum-only, bound-only, and finite-time GHD entropies.

Default run:
    python src/analyze_density_bound_state.py

The calculation uses the exact finite-chain spectral decomposition at N=80 and
N_b=8192.  The observation times are chosen below the first return time from
the far reservoir boundary.  GHD is evaluated with the finite image sums.
Results are written to analysis/density_defect_bound_state.csv and .json.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh_tridiagonal
from threadpoolctl import threadpool_limits

from density_defect_bound_state import (
    analytic_density_bound_state,
    finite_chain_bound_state_check,
)
from free_fermion_core import FreeFermionParameters, hamiltonian_bands
from free_fermion_hydrodynamics import FreeFermionHydrodynamics


PARAMETERS = FreeFermionParameters(
    subsystem_size=80,
    reservoir_size=8192,
    hopping=0.5,
    defect_ratio=0.8,
)
TIMES = (3000.0, 5000.0, 7000.0)
MOMENTUM_POINTS = 1024
SPATIAL_STEP = 4
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "analysis"


def entropy_from_correlation(correlation: np.ndarray) -> float:
    """Entropy of a Hermitian restricted correlation matrix."""
    hermitian = 0.5 * (correlation + correlation.conj().T)
    occupations = np.linalg.eigvalsh(hermitian).real
    occupations = np.clip(occupations, 1e-14, 1.0 - 1e-14)
    return float(
        -np.sum(
            occupations * np.log(occupations)
            + (1.0 - occupations) * np.log(1.0 - occupations)
        )
    )


def exact_spectral_entropy_decomposition(
    energies: np.ndarray,
    eigenvectors: np.ndarray,
    subsystem_size: int,
    time: float,
    bound_index: int,
) -> dict[str, float]:
    """Evaluate full, continuum-only, and bound-only correlation entropies.

    W = P_A U(t) P_A is split into its bound eigenmode and continuum parts.
    The three correlation matrices are W W^dagger, W_cont W_cont^dagger,
    and W_bound W_bound^dagger.  Because entropy is nonlinear, the full
    entropy need not equal the sum of the two separately evaluated entropies.
    """
    u_sub = eigenvectors[:subsystem_size, :]
    phases = np.exp(1j * energies * time)
    w_full = (u_sub * phases) @ u_sub.conj().T

    u_bound = u_sub[:, bound_index : bound_index + 1]
    phase_bound = np.exp(1j * energies[bound_index] * time)
    w_bound = (u_bound * phase_bound) @ u_bound.conj().T
    w_continuum = w_full - w_bound

    c_full = w_full @ w_full.conj().T
    c_continuum = w_continuum @ w_continuum.conj().T
    c_bound = w_bound @ w_bound.conj().T

    s_full = entropy_from_correlation(c_full)
    s_continuum = entropy_from_correlation(c_continuum)
    s_bound = entropy_from_correlation(c_bound)
    return {
        "exact_full_entropy": s_full,
        "microscopic_continuum_only_entropy": s_continuum,
        "bound_only_entropy": s_bound,
        "continuum_plus_bound_entropy": s_continuum + s_bound,
        "entropy_nonadditivity_residual": s_full - s_continuum - s_bound,
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    analytic = analytic_density_bound_state(PARAMETERS)

    diagonal, off_diagonal = hamiltonian_bands("density", PARAMETERS)
    with threadpool_limits(limits=1):
        energies, eigenvectors = eigh_tridiagonal(
            diagonal, off_diagonal, lapack_driver="stemr"
        )
        finite_check = finite_chain_bound_state_check(
            PARAMETERS, spectrum=(energies, eigenvectors)
        )
        bound_index = int(np.argmax(energies))
        if energies[bound_index] <= 2.0 * PARAMETERS.hopping:
            raise RuntimeError("No isolated density-defect eigenvalue found above the band")

        hydro = FreeFermionHydrodynamics(
            "density", PARAMETERS, momentum_points=MOMENTUM_POINTS
        )
        rows: list[dict[str, float]] = []
        for time in TIMES:
            exact_parts = exact_spectral_entropy_decomposition(
                energies,
                eigenvectors,
                PARAMETERS.subsystem_size,
                time,
                bound_index,
            )
            s_ghd, _ = hydro.entropy_regions(
                time, spatial_step=SPATIAL_STEP
            )
            gap = exact_parts["exact_full_entropy"] - s_ghd
            row = {
                "time": time,
                **exact_parts,
                "finite_time_ghd_entropy": s_ghd,
                "exact_minus_ghd_gap": gap,
                "gap_minus_bound_only_entropy": gap - analytic.restricted_mode_entropy,
                "bound_entropy_fraction_of_exact_ghd_gap": (
                    analytic.restricted_mode_entropy / gap if gap > 0 else float("nan")
                ),
                "microscopic_continuum_minus_ghd": (
                    exact_parts["microscopic_continuum_only_entropy"] - s_ghd
                ),
            }
            rows.append(row)

    csv_path = OUTPUT_DIR / "density_defect_bound_state.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    payload = {
        "parameters": {
            "subsystem_size": PARAMETERS.subsystem_size,
            "reservoir_size": PARAMETERS.reservoir_size,
            "hopping": PARAMETERS.hopping,
            "defect_ratio": PARAMETERS.defect_ratio,
            "defect_coupling": PARAMETERS.defect_coupling,
            "momentum_points": MOMENTUM_POINTS,
            "spatial_step": SPATIAL_STEP,
            "times": list(TIMES),
        },
        "analytic_bound_state": {
            **analytic.__dict__,
            "interpretation": (
                "Standalone entropy of the rank-one bound-only correlation contribution; "
                "not assumed additive with continuum entropy."
            ),
        },
        "finite_chain_spectral_check": finite_check,
        "results": rows,
        "limitations": [
            "The entropy is nonlinear, so full entropy is not exactly the sum of continuum-only and bound-only entropies.",
            "The finite-time GHD expression contains propagating scattering modes and does not explicitly include the isolated bound state.",
            "The finite-reservoir times are chosen below the first return from the far reservoir boundary; they do not establish the strict infinite-time limit.",
            "The remaining continuum/GHD difference is not assigned to a single cause in this diagnostic.",
        ],
    }
    json_path = OUTPUT_DIR / "density_defect_bound_state.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"Analytic bound-state energy: {analytic.energy:.9f}")
    print(f"Continuum upper edge: {2.0 * PARAMETERS.hopping:.9f}")
    print(f"Bound-only restricted entropy: {analytic.restricted_mode_entropy:.9f}")
    print(f"Wrote {csv_path}")
    for row in rows:
        print(
            f"t={row['time']:.0f}: S_exact={row['exact_full_entropy']:.6f}, "
            f"S_GHD={row['finite_time_ghd_entropy']:.6f}, "
            f"gap={row['exact_minus_ghd_gap']:.6f}, "
            f"bound-only={row['bound_only_entropy']:.6f}, "
            f"continuum-only={row['microscopic_continuum_only_entropy']:.6f}, "
            f"nonadditivity={row['entropy_nonadditivity_residual']:.6f}"
        )


if __name__ == "__main__":
    main()
