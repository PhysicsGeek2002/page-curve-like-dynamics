"""Regression tests for the Chapter 2 free-fermion implementation."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from free_fermion_core import (  # noqa: E402
    FreeFermionParameters,
    bond_current,
    diagonalize_defect,
    entanglement_entropy,
    hamiltonian_bands,
    page_time,
)
from free_fermion_hydrodynamics import FreeFermionHydrodynamics  # noqa: E402
from density_defect_bound_state import (  # noqa: E402
    analytic_density_bound_state,
    finite_chain_bound_state_check,
)


def small_parameters() -> FreeFermionParameters:
    return FreeFermionParameters(
        subsystem_size=8,
        reservoir_size=24,
        hopping=0.5,
        defect_ratio=0.8,
    )


def dense_correlation(defect: str, params: FreeFermionParameters, time: float) -> np.ndarray:
    """Independent small-system evaluation of C(t)=exp(iht) C(0) exp(-iht)."""
    diagonal, off_diagonal = hamiltonian_bands(defect, params)
    hamiltonian = np.diag(diagonal)
    hamiltonian += np.diag(off_diagonal, k=1)
    hamiltonian += np.diag(off_diagonal, k=-1)
    energies, vectors = np.linalg.eigh(hamiltonian)
    phase = np.exp(1j * energies * time)
    propagator = (vectors * phase) @ vectors.T

    initial_correlation = np.zeros_like(hamiltonian)
    initial_correlation[: params.subsystem_size, : params.subsystem_size] = np.eye(
        params.subsystem_size
    )
    return propagator @ initial_correlation @ propagator.conj().T


def entropy_from_correlation(correlation: np.ndarray) -> float:
    occupations = np.linalg.eigvalsh(correlation).real
    occupations = np.clip(occupations, 1e-12, 1.0 - 1e-12)
    return float(
        -np.sum(
            occupations * np.log(occupations)
            + (1.0 - occupations) * np.log(1.0 - occupations)
        )
    )


def test_defect_hamiltonian_structure() -> None:
    params = small_parameters()
    n = params.subsystem_size
    g = params.hopping
    gc = params.defect_coupling

    diagonal, off_diagonal = hamiltonian_bands("conformal", params)
    assert np.isclose(off_diagonal[n - 1], -gc)
    assert np.isclose(diagonal[n - 1], np.sqrt(g**2 - gc**2))
    assert np.isclose(diagonal[n], -np.sqrt(g**2 - gc**2))

    diagonal, off_diagonal = hamiltonian_bands("hopping", params)
    assert np.isclose(off_diagonal[n - 1], -gc)
    assert np.allclose(diagonal, 0.0)

    diagonal, off_diagonal = hamiltonian_bands("density", params)
    assert np.isclose(off_diagonal[n - 1], -g)
    assert np.isclose(diagonal[n - 1], gc)
    assert np.isclose(diagonal[n], gc)


def test_scattering_probabilities_are_normalized() -> None:
    params = small_parameters()
    for defect in ("conformal", "hopping", "density"):
        hydro = FreeFermionHydrodynamics(defect, params, momentum_points=512)
        assert np.all(hydro.R >= 0.0)
        assert np.all(hydro.R <= 1.0)
        assert np.all(hydro.T >= 0.0)
        assert np.all(hydro.T <= 1.0)
        assert np.allclose(hydro.R + hydro.T, 1.0, atol=1e-12)


def test_initial_entanglement_entropy_is_zero() -> None:
    params = small_parameters()
    for defect in ("conformal", "hopping", "density"):
        energies, vectors = diagonalize_defect(defect, params)
        entropy = entanglement_entropy(
            energies, vectors, params.subsystem_size, time=0.0
        )
        assert abs(entropy) < 1e-8


def test_optimized_entropy_matches_independent_full_matrix_evolution() -> None:
    params = small_parameters()
    time = 1.7
    n = params.subsystem_size
    for defect in ("conformal", "hopping", "density"):
        energies, vectors = diagonalize_defect(defect, params)
        optimized = entanglement_entropy(energies, vectors, n, time)
        direct = dense_correlation(defect, params, time)
        independent = entropy_from_correlation(direct[:n, :n])
        assert np.isclose(optimized, independent, rtol=1e-10, atol=1e-10)


def test_current_uses_the_actual_junction_bond_hopping_and_continuity() -> None:
    params = small_parameters()
    n = params.subsystem_size
    time = 0.37
    dt = 1e-5

    for defect in ("conformal", "hopping", "density"):
        c_minus = dense_correlation(defect, params, time - dt)
        c_now = dense_correlation(defect, params, time)
        c_plus = dense_correlation(defect, params, time + dt)

        particle_number_minus = np.trace(c_minus[:n, :n]).real
        particle_number_plus = np.trace(c_plus[:n, :n]).real
        d_number_dt = (particle_number_plus - particle_number_minus) / (2.0 * dt)

        bond_hopping = params.hopping if defect == "density" else params.defect_coupling
        current = bond_current(c_now[n - 1, n], bond_hopping)
        assert abs(d_number_dt + current) < 2e-7


def test_initial_hydrodynamic_density_is_step_profile() -> None:
    params = small_parameters()
    for defect in ("conformal", "hopping", "density"):
        hydro = FreeFermionHydrodynamics(defect, params, momentum_points=512)
        values = hydro.density_grid(np.array([-4.0, -2.0, 2.0, 5.0]), time=0.0)
        assert np.allclose(values[:2], 1.0, atol=2e-3)
        assert np.allclose(values[2:], 0.0, atol=2e-3)


def test_page_time_scale_uses_bulk_hopping_for_all_defects() -> None:
    params = FreeFermionParameters(
        subsystem_size=12,
        reservoir_size=30,
        hopping=0.4,
        defect_ratio=0.8,
    )
    for defect in ("conformal", "hopping", "density"):
        assert np.isclose(page_time(defect, params), 12.0 / 0.4)


def test_hydrodynamic_transport_scales_with_bulk_group_velocity() -> None:
    params_g05 = FreeFermionParameters(
        subsystem_size=8, reservoir_size=24, hopping=0.5, defect_ratio=0.8
    )
    params_g04 = FreeFermionParameters(
        subsystem_size=8, reservoir_size=24, hopping=0.4, defect_ratio=0.8
    )
    positions = np.arange(-10.0, 16.0)
    hydro_g05 = FreeFermionHydrodynamics(
        "hopping", params_g05, momentum_points=512
    )
    hydro_g04 = FreeFermionHydrodynamics(
        "hopping", params_g04, momentum_points=512
    )
    # 2*g*t is the same in both runs, so the Euler-scale occupation is identical.
    n_g05 = hydro_g05.occupation_grid(positions, time=2.0)
    n_g04 = hydro_g04.occupation_grid(positions, time=2.5)
    assert np.allclose(n_g05, n_g04, atol=1e-12)


def test_gHD_occupation_respects_the_two_momentum_branches() -> None:
    params = small_parameters()
    hydro = FreeFermionHydrodynamics("density", params, momentum_points=512)
    positions = np.array([-6.0, -3.0, -1.0, 2.0, 6.0])
    time = 3.7

    actual = hydro.occupation_grid(positions, time)
    n = params.subsystem_size
    x = positions[:, None]
    displacement = (2.0 * params.hopping * time) * hydro.sin_k[None, :]
    reflection = hydro.R[None, :]
    transmission = hydro.T[None, :]
    negative_positions = np.flatnonzero(positions <= 0.0)
    positive_positions = np.flatnonzero(positions > 0.0)
    nonnegative_momenta = np.flatnonzero(hydro.k >= 0.0)
    negative_momenta = np.flatnonzero(hydro.k < 0.0)
    expected = np.zeros_like(actual)

    s_max = int(
        np.ceil(
            (np.max(np.abs(positions)) + 2.0 * params.hopping * time + 2 * n)
            / (2 * n)
        )
    )
    for s in range(s_max + 1):
        window = ((-x - 2 * s * n + displacement) > 0.0).astype(float) - (
            (-x - 2 * s * n - 2 * n + displacement) > 0.0
        ).astype(float)
        expected[positive_positions] += (
            transmission * reflection**s * window[positive_positions]
        )
        index = np.ix_(negative_positions, nonnegative_momenta)
        expected[index] += (reflection**s * window)[index]

    for s in range(s_max + 1):
        left_window = ((x - 2 * s * n - displacement) > 0.0).astype(float) - (
            (x - 2 * s * n - n - displacement) > 0.0
        ).astype(float)
        right_window = ((-x + 2 * s * n + displacement) > 0.0).astype(float) - (
            (-x + 2 * s * n - n + displacement) > 0.0
        ).astype(float)
        index = np.ix_(negative_positions, negative_momenta)
        expected[index] += (reflection ** (s + 1) * left_window)[index]
        expected[index] += (reflection**s * right_window)[index]

    expected = np.clip(expected, 0.0, 1.0)
    assert np.allclose(actual, expected, atol=1e-12)
    assert np.all(actual >= 0.0)
    assert np.all(actual <= 1.0)


def test_initial_hydrodynamic_occupation_is_filled_on_the_subsystem_side() -> None:
    params = small_parameters()
    hydro = FreeFermionHydrodynamics("density", params, momentum_points=512)
    positions = np.array([-6.0, -3.0, -1.0])
    occupation = hydro.occupation_grid(positions, time=0.0)
    assert np.allclose(occupation, 1.0, atol=1e-12)



def legacy_unrestricted_gHD_occupation(
    hydro: FreeFermionHydrodynamics, positions: np.ndarray, time: float
) -> np.ndarray:
    """Recreate the archived all-k branch sum followed by its [0, 1] cap."""
    n = hydro.params.subsystem_size
    positions = np.asarray(positions, dtype=float)
    x = positions[:, None]
    displacement = (
        2.0 * hydro.params.hopping * time * hydro.sin_k[None, :]
    )
    positive = positions > 0.0
    negative = ~positive
    s_max = int(
        np.ceil(
            (np.max(np.abs(positions)) + 2.0 * hydro.params.hopping * time + 2 * n)
            / (2 * n)
        )
    )
    reflection = hydro.R[None, :]
    transmission = hydro.T[None, :]
    result = np.zeros((positions.size, hydro.k.size), dtype=float)

    for s in range(s_max + 1):
        window = ((-x - 2 * s * n + displacement) > 0.0).astype(float) - (
            (-x - 2 * s * n - 2 * n + displacement) > 0.0
        ).astype(float)
        result[positive] += transmission * reflection**s * window[positive]
        result[negative] += reflection**s * window[negative]

    for s in range(s_max + 1):
        left_window = ((x - 2 * s * n - displacement) > 0.0).astype(float) - (
            (x - 2 * s * n - n - displacement) > 0.0
        ).astype(float)
        right_window = ((-x + 2 * s * n + displacement) > 0.0).astype(float) - (
            (-x + 2 * s * n - n + displacement) > 0.0
        ).astype(float)
        result[negative] += reflection ** (s + 1) * left_window[negative]
        result[negative] += reflection**s * right_window[negative]

    return np.clip(result, 0.0, 1.0)


def test_branch_resolved_gHD_matches_archived_clipped_output_on_physical_domain() -> None:
    params = small_parameters()
    positions = np.arange(-params.subsystem_size, 4 * params.subsystem_size + 1, 1.0)
    for defect in ("conformal", "hopping", "density"):
        hydro = FreeFermionHydrodynamics(defect, params, momentum_points=256)
        for time in (0.0, 3.0, 2.0 * params.subsystem_size, 40.0):
            branch_resolved = hydro.occupation_grid(positions, time)
            archived = legacy_unrestricted_gHD_occupation(hydro, positions, time)
            assert np.allclose(branch_resolved, archived, atol=1e-12)


def test_density_defect_has_expected_analytic_bound_state() -> None:
    params = FreeFermionParameters(
        subsystem_size=40, reservoir_size=40, hopping=0.5, defect_ratio=0.8
    )
    state = analytic_density_bound_state(params)
    assert np.isclose(state.decay_factor, 5.0 / 9.0)
    assert np.isclose(state.energy, 1.1777777777777778)
    assert state.energy > 2.0 * params.hopping
    assert np.isclose(state.left_probability, 0.5)
    assert np.isclose(state.right_probability, 0.5)
    assert np.isclose(state.restricted_correlation_eigenvalue, 0.25)
    assert np.isclose(state.restricted_mode_entropy, 0.5623351446188083)


def test_finite_density_defect_spectrum_contains_analytic_bound_state() -> None:
    params = FreeFermionParameters(
        subsystem_size=40, reservoir_size=40, hopping=0.5, defect_ratio=0.8
    )
    check = finite_chain_bound_state_check(params)
    assert check["finite_chain_energy"] > check["continuum_upper_edge"]
    assert np.isclose(check["finite_chain_energy"], check["analytic_energy"], atol=1e-10)
    assert np.isclose(check["left_probability"], 0.5, atol=1e-10)
    assert np.isclose(check["right_probability"], 0.5, atol=1e-10)
    assert np.isclose(check["restricted_correlation_eigenvalue"], 0.25, atol=1e-10)
