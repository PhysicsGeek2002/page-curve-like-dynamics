"""Analytical and numerical diagnostics for the density-defect bound state.

The density defect adds equal positive onsite potentials g_c to the two
junction sites while leaving the junction hopping equal to the bulk hopping g.
For an infinite chain this supports one exponentially localized state above the
continuum band.  This module records its analytic properties and provides a
finite-chain numerical check.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from free_fermion_core import FreeFermionParameters, diagonalize_defect


@dataclass(frozen=True)
class DensityBoundState:
    """Infinite-chain density-defect bound-state properties."""

    decay_factor: float
    energy: float
    left_probability: float
    right_probability: float
    initial_mode_occupation: float
    restricted_correlation_eigenvalue: float
    restricted_mode_entropy: float


def binary_entropy(value: float) -> float:
    """Binary entropy h(p), in nats."""
    if not 0.0 <= value <= 1.0:
        raise ValueError("value must lie in [0, 1]")
    if value in (0.0, 1.0):
        return 0.0
    return float(-value * np.log(value) - (1.0 - value) * np.log(1.0 - value))


def analytic_density_bound_state(
    params: FreeFermionParameters,
) -> DensityBoundState:
    """Return the localized state for the infinite density-defect chain.

    Set q = g/(g+g_c).  With the junction bond between sites 0 and 1, a
    normalized bound-state wavefunction is proportional to (-q)^(-j) for
    j <= 0 and to -(-q)^(j-1) for j >= 1.  Its energy is
    E_b = g(q + q^{-1}); each half-chain carries probability 1/2.

    The initially occupied half-chain therefore gives the bound orbital
    occupation 1/2.  Restricting its one-particle correlation contribution
    back to the left subsystem produces a rank-one eigenvalue 1/4 and the
    corresponding standalone binary entropy h(1/4).  This is the entropy of
    the bound-only correlation contribution, not an assertion that entropy
    is additive when the continuum contribution is included.
    """
    g = params.hopping
    gc = params.defect_coupling
    q = g / (g + gc)
    energy = g * (q + 1.0 / q)
    left_probability = 0.5
    right_probability = 0.5
    initial_occupation = left_probability
    restricted_eigenvalue = initial_occupation * left_probability
    return DensityBoundState(
        decay_factor=q,
        energy=energy,
        left_probability=left_probability,
        right_probability=right_probability,
        initial_mode_occupation=initial_occupation,
        restricted_correlation_eigenvalue=restricted_eigenvalue,
        restricted_mode_entropy=binary_entropy(restricted_eigenvalue),
    )


def finite_chain_bound_state_check(
    params: FreeFermionParameters,
    spectrum: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, float]:
    """Find the outlier mode, reusing a previously computed spectrum if given."""
    if spectrum is None:
        energies, vectors = diagonalize_defect("density", params)
    else:
        energies, vectors = spectrum
    index = int(np.argmax(energies))
    vector = vectors[:, index]
    n = params.subsystem_size
    left_probability = float(np.sum(np.abs(vector[:n]) ** 2))
    right_probability = float(np.sum(np.abs(vector[n:]) ** 2))
    analytic = analytic_density_bound_state(params)
    return {
        "finite_chain_energy": float(energies[index]),
        "continuum_upper_edge": float(2.0 * params.hopping),
        "analytic_energy": analytic.energy,
        "left_probability": left_probability,
        "right_probability": right_probability,
        "analytic_left_probability": analytic.left_probability,
        "analytic_right_probability": analytic.right_probability,
        "restricted_correlation_eigenvalue": (
            analytic.initial_mode_occupation * left_probability
        ),
        "analytic_restricted_correlation_eigenvalue": (
            analytic.restricted_correlation_eigenvalue
        ),
        "bound_state_index": float(index),
    }


def as_serializable_properties(params: FreeFermionParameters) -> dict[str, float]:
    """Return analytic properties as a JSON-friendly dictionary."""
    return asdict(analytic_density_bound_state(params))
