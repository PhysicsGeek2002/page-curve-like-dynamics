"""Regression tests for the Chapter 2 free-fermion implementation."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from free_fermion_core import (  # noqa: E402
    FreeFermionParameters,
    bond_current,
    bond_current_series,
    diagonalize_defect,
    entanglement_entropy,
    hamiltonian_bands,
    page_time,
)
from free_fermion_hydrodynamics import FreeFermionHydrodynamics  # noqa: E402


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

def test_exact_bond_current_series_matches_dense_correlation_for_all_defects() -> None:
    params = small_parameters()
    times = np.array([0.0, 0.37, 1.7, 3.4])
    n = params.subsystem_size

    for defect in ("conformal", "hopping", "density"):
        returned_times, actual = bond_current_series(defect, params, times)
        junction_hopping = (
            params.hopping if defect == "density" else params.defect_coupling
        )
        expected = np.array(
            [
                bond_current(
                    dense_correlation(defect, params, float(time))[n - 1, n],
                    junction_hopping,
                )
                for time in times
            ]
        )
        assert np.array_equal(returned_times, times)
        assert np.allclose(actual, expected, rtol=1e-11, atol=1e-11)

def test_hopping_defect_no_defect_limit_is_finite() -> None:
    params = FreeFermionParameters(
        subsystem_size=8,
        reservoir_size=24,
        hopping=0.5,
        defect_ratio=1.0,
    )
    hydro = FreeFermionHydrodynamics("hopping", params, momentum_points=512)
    assert np.all(np.isfinite(hydro.R))
    assert np.all(np.isfinite(hydro.T))
    assert np.allclose(hydro.R, 0.0, atol=0.0)
    assert np.allclose(hydro.T, 1.0, atol=0.0)

