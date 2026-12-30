"""Small regression tests for the Chapter 2 free-fermion routines."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from free_fermion_core import (  # noqa: E402
    FreeFermionParameters, diagonalize_defect, entanglement_entropy, hamiltonian_bands
)
from free_fermion_hydrodynamics import FreeFermionHydrodynamics  # noqa: E402


def small_params():
    return FreeFermionParameters(8, 24, 0.5, 0.8)


def test_defect_hamiltonian_entries():
    p = small_params()
    N, g, gc = p.subsystem_size, p.hopping, p.defect_coupling
    d, e = hamiltonian_bands("conformal", p)
    assert np.isclose(e[N - 1], -gc)
    assert np.isclose(d[N - 1], np.sqrt(g*g - gc*gc))
    assert np.isclose(d[N], -np.sqrt(g*g - gc*gc))
    d, e = hamiltonian_bands("hopping", p)
    assert np.isclose(e[N - 1], -gc)
    assert np.allclose(d, 0.0)
    d, e = hamiltonian_bands("density", p)
    assert np.isclose(e[N - 1], -g)
    assert np.isclose(d[N - 1], gc)
    assert np.isclose(d[N], gc)


def test_scattering_probabilities_sum_to_one():
    p = small_params()
    for defect in ("conformal", "hopping", "density"):
        h = FreeFermionHydrodynamics(defect, p, momentum_points=512)
        assert np.all((h.R >= 0.0) & (h.R <= 1.0))
        assert np.all((h.T >= 0.0) & (h.T <= 1.0))
        assert np.allclose(h.R + h.T, 1.0, atol=1e-12)


def test_initial_entanglement_entropy_is_zero():
    p = small_params()
    for defect in ("conformal", "hopping", "density"):
        E, U = diagonalize_defect(defect, p)
        S = entanglement_entropy(E, U, p.subsystem_size, 0.0)
        assert abs(S) < 1e-8


def test_initial_hydrodynamic_density_is_step_profile():
    p = small_params()
    for defect in ("conformal", "hopping", "density"):
        h = FreeFermionHydrodynamics(defect, p, momentum_points=512)
        rho = h.density_grid(np.array([-4.0, -2.0, 2.0, 5.0]), 0.0)
        assert np.allclose(rho[:2], 1.0, atol=2e-3)
        assert np.allclose(rho[2:], 0.0, atol=2e-3)
