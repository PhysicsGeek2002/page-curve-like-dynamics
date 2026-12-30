"""Shared numerical routines for the free-fermion defect model."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.linalg import eigh_tridiagonal

Defect = Literal["conformal", "hopping", "density"]


@dataclass(frozen=True)
class FreeFermionParameters:
    """Finite subsystem coupled to an empty reservoir."""

    subsystem_size: int = 80
    reservoir_size: int = 4096
    hopping: float = 0.5
    defect_ratio: float = 0.8  # lambda = g_c / g

    def __post_init__(self) -> None:
        if self.subsystem_size < 1 or self.reservoir_size < 1:
            raise ValueError("Subsystem and reservoir sizes must be positive")
        if self.hopping <= 0:
            raise ValueError("hopping must be positive")
        if not 0.0 < self.defect_ratio <= 1.0:
            raise ValueError("defect_ratio must lie in (0, 1]")

    @property
    def total_size(self) -> int:
        return self.subsystem_size + self.reservoir_size

    @property
    def defect_coupling(self) -> float:
        return self.defect_ratio * self.hopping


def hamiltonian_bands(defect: Defect, params: FreeFermionParameters):
    """Return diagonal/off-diagonal arrays for the single-particle Hamiltonian."""
    n = params.total_size
    N = params.subsystem_size
    g = params.hopping
    gc = params.defect_coupling
    diagonal = np.zeros(n, dtype=float)
    off_diagonal = np.full(n - 1, -g, dtype=float)

    if defect == "conformal":
        off_diagonal[N - 1] = -gc
        onsite = np.sqrt(max(g * g - gc * gc, 0.0))
        diagonal[N - 1], diagonal[N] = onsite, -onsite
    elif defect == "hopping":
        off_diagonal[N - 1] = -gc
    elif defect == "density":
        diagonal[N - 1], diagonal[N] = gc, gc
    else:
        raise ValueError(f"Unknown defect type: {defect!r}")
    return diagonal, off_diagonal


def diagonalize_defect(defect: Defect, params: FreeFermionParameters):
    """Diagonalize the real symmetric tridiagonal single-particle Hamiltonian."""
    diagonal, off_diagonal = hamiltonian_bands(defect, params)
    return eigh_tridiagonal(diagonal, off_diagonal, lapack_driver="stemr")


def entanglement_entropy(
    energies: np.ndarray,
    eigenvectors: np.ndarray,
    subsystem_size: int,
    time: float,
    clip: float = 1e-12,
) -> float:
    """Compute von Neumann entropy from the restricted correlation matrix.

    For an initially filled subsystem, the subsystem block of the propagator is
    W(t) = U_S diag(exp(i E t)) U_S^dagger and C_S(t) = W(t) W(t)^dagger.
    """
    U_s = eigenvectors[:subsystem_size, :]
    phase = np.exp(1j * energies * time)
    W = (U_s * phase) @ U_s.conj().T
    C = W @ W.conj().T
    occupations = np.linalg.eigvalsh(C).real
    occupations = np.clip(occupations, clip, 1.0 - clip)
    return float(-np.sum(
        occupations * np.log(occupations)
        + (1.0 - occupations) * np.log(1.0 - occupations)
    ))


def entropy_series(defect: Defect, params: FreeFermionParameters, times: np.ndarray):
    """Return times and exact microscopic subsystem entanglement entropy."""
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or times.size == 0 or np.any(times < 0):
        raise ValueError("times must be a non-empty, non-negative 1-D array")
    energies, eigenvectors = diagonalize_defect(defect, params)
    entropy = np.array([
        entanglement_entropy(energies, eigenvectors, params.subsystem_size, float(t))
        for t in times
    ])
    return times, entropy


def page_time(defect: Defect, params: FreeFermionParameters) -> float:
    """Return the Page-time proxy used for the Chapter 2 late-time plots."""
    if defect in ("conformal", "hopping"):
        return 2.0 * params.subsystem_size
    return params.subsystem_size / params.hopping
