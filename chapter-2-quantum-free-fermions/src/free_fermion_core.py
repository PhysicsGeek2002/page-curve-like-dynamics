"""Shared numerical routines for the free-fermion defect model.

The Hamiltonian is real, symmetric, and tridiagonal.  Using a tridiagonal
(eigenvalue, eigenvector) decomposition avoids constructing a dense Hamiltonian.
For a subsystem initially filled with N fermions, the restricted correlation
matrix can be evaluated from the subsystem block of the single-particle
propagator, reducing each entropy evaluation to an N x N eigensystem.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.linalg import eigh_tridiagonal

Defect = Literal["conformal", "hopping", "density"]


@dataclass(frozen=True)
class FreeFermionParameters:
    """Parameters defining a finite subsystem coupled to a reservoir."""

    subsystem_size: int = 80
    reservoir_size: int = 4096
    hopping: float = 0.5
    defect_ratio: float = 0.8  # lambda = g_c / g

    def __post_init__(self) -> None:
        if self.subsystem_size < 1:
            raise ValueError("subsystem_size must be positive")
        if self.reservoir_size < 1:
            raise ValueError("reservoir_size must be positive")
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


def hamiltonian_bands(
    defect: Defect, params: FreeFermionParameters
) -> tuple[np.ndarray, np.ndarray]:
    """Return diagonal and off-diagonal arrays for the single-particle Hamiltonian.

    Site indices are ordered from the initially filled subsystem (first N sites)
    to the reservoir.  The defect lies between array indices N-1 and N.
    """
    n = params.total_size
    N = params.subsystem_size
    g = params.hopping
    gc = params.defect_coupling

    diagonal = np.zeros(n, dtype=float)
    off_diagonal = np.full(n - 1, -g, dtype=float)

    if defect == "conformal":
        off_diagonal[N - 1] = -gc
        onsite = np.sqrt(max(g * g - gc * gc, 0.0))
        diagonal[N - 1] = onsite
        diagonal[N] = -onsite
    elif defect == "hopping":
        off_diagonal[N - 1] = -gc
    elif defect == "density":
        diagonal[N - 1] = gc
        diagonal[N] = gc
    else:
        raise ValueError(f"Unknown defect type: {defect!r}")

    return diagonal, off_diagonal


def diagonalize_defect(
    defect: Defect, params: FreeFermionParameters
) -> tuple[np.ndarray, np.ndarray]:
    """Diagonalize the tridiagonal Hamiltonian with real symmetric routines."""
    diagonal, off_diagonal = hamiltonian_bands(defect, params)
    energies, eigenvectors = eigh_tridiagonal(
        diagonal, off_diagonal, lapack_driver="stemr"
    )
    return energies, eigenvectors


def entanglement_entropy(
    energies: np.ndarray,
    eigenvectors: np.ndarray,
    subsystem_size: int,
    time: float,
    clip: float = 1e-12,
) -> float:
    """Compute subsystem von Neumann entropy at one time.

    If U_S contains the first N rows of the single-particle eigenvector matrix,
    the subsystem block of the propagator is

        W(t) = U_S diag(exp(i E t)) U_S^dagger.

    The restricted correlation matrix for the initially filled subsystem is
    C_S(t) = W(t) W(t)^dagger.  This is algebraically equivalent to evolving
    the full correlation matrix and then restricting it to the subsystem.
    """
    U_s = eigenvectors[:subsystem_size, :]
    phase = np.exp(1j * energies * time)
    propagator_block = (U_s * phase) @ U_s.conj().T
    correlation = propagator_block @ propagator_block.conj().T
    occupations = np.linalg.eigvalsh(correlation).real
    occupations = np.clip(occupations, clip, 1.0 - clip)
    return float(
        -np.sum(
            occupations * np.log(occupations)
            + (1.0 - occupations) * np.log(1.0 - occupations)
        )
    )


def entropy_series(
    defect: Defect,
    params: FreeFermionParameters,
    times: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact microscopic entanglement entropy over a time grid."""
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or times.size == 0:
        raise ValueError("times must be a non-empty one-dimensional array")
    if np.any(times < 0):
        raise ValueError("times must be non-negative")

    energies, eigenvectors = diagonalize_defect(defect, params)
    entropy = np.array(
        [
            entanglement_entropy(
                energies, eigenvectors, params.subsystem_size, float(t)
            )
            for t in times
        ],
        dtype=float,
    )
    return times, entropy


def bond_current(c_ij: complex, hopping: float) -> float:
    """Return the particle current through a nearest-neighbour bond.

    With the hopping convention ``h[i, i+1] = -hopping``, the current is
    ``2 * hopping * Im(C[i, i+1])`` for the correlation-matrix convention
    used in this project.  The local bond hopping matters: it is ``g_c`` for
    conformal/hopping defects and remains ``g`` for a density defect.
    """
    if not np.isfinite(hopping) or hopping < 0:
        raise ValueError("hopping must be a finite non-negative number")
    return float(2.0 * hopping * np.imag(c_ij))




def bond_current_series(
    defect: Defect,
    params: FreeFermionParameters,
    times: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the exact microscopic current through the defect bond.

    The initially occupied subsystem consists of the first N sites. If U
    diagonalizes the single-particle Hamiltonian, define the amplitudes from
    each junction site into the initially occupied subspace by

        W_i,a(t) = sum_m U[i,m] exp(i E_m t) U[a,m]^*.

    Then C[i,j](t) = sum_a W_i,a(t) W_j,a(t)^*. This evaluates the required
    off-diagonal correlation-matrix element without constructing the full
    time-dependent correlation matrix.

    The prefactor uses the actual junction-bond hopping: g_c for conformal
    and hopping defects, and bulk g for the density defect, whose junction
    hopping is unchanged.
    """
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or times.size == 0:
        raise ValueError("times must be a non-empty one-dimensional array")
    if np.any(times < 0):
        raise ValueError("times must be non-negative")

    energies, eigenvectors = diagonalize_defect(defect, params)
    occupied = eigenvectors[: params.subsystem_size, :]
    occupied_h = occupied.conj().T
    left_row = eigenvectors[params.subsystem_size - 1, :]
    right_row = eigenvectors[params.subsystem_size, :]
    junction_hopping = (
        params.hopping if defect == "density" else params.defect_coupling
    )

    current = np.empty(times.size, dtype=float)
    for index, time in enumerate(times):
        phase = np.exp(1j * energies * float(time))
        left_amplitudes = (left_row * phase) @ occupied_h
        right_amplitudes = (right_row * phase) @ occupied_h
        c_ij = np.dot(left_amplitudes, right_amplitudes.conj())
        current[index] = bond_current(c_ij, junction_hopping)

    return times, current

def page_time(defect: Defect, params: FreeFermionParameters) -> float:
    """Return the ballistic Page-time scale used to mark the plots.

    The maximum group velocity of the homogeneous chain is ``2*g``.  The
    round-trip scale across a subsystem of length ``N`` is therefore
    ``2*N/(2*g) = N/g``.  At the thesis value ``g=0.5`` this is ``2*N``.
    The scale is independent of the local defect label; the defect changes
    scattering probabilities, not the bulk maximum group velocity.
    """
    del defect  # retained in the signature for call-site clarity
    return params.subsystem_size / params.hopping
