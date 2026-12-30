"""Euler-scale free-fermion hydrodynamic occupations and observables."""
from __future__ import annotations

import numpy as np

from free_fermion_core import Defect, FreeFermionParameters


class FreeFermionHydrodynamics:
    """Evaluate the Chapter 2 GHD solution on a discrete momentum grid."""

    def __init__(
        self, defect: Defect, params: FreeFermionParameters, momentum_points: int = 2048
    ) -> None:
        if momentum_points < 32:
            raise ValueError("momentum_points must be at least 32")
        self.defect = defect
        self.params = params
        self.k = np.linspace(-np.pi, np.pi, momentum_points, endpoint=False)
        self.dk = 2.0 * np.pi / momentum_points
        self.sin_k = np.sin(self.k)
        self.R, self.T = self._scattering_probabilities()

    def _scattering_probabilities(self):
        lam = self.params.defect_ratio
        if self.defect == "conformal":
            R = np.full_like(self.k, 1.0 - lam**2)
            T = np.full_like(self.k, lam**2)
        elif self.defect == "hopping":
            lam2 = lam**2
            den = lam**4 + 1.0 - 2.0 * lam2 * np.cos(2.0 * self.k)
            R = (lam2 - 1.0)**2 / den
            T = 1.0 - R
        elif self.defect == "density":
            lam2 = lam**2
            num = lam2 * (lam - 2.0 * np.cos(self.k))**2
            den = (
                2.0 + 2.0 * lam2 + lam2**2
                - 4.0 * lam**3 * np.cos(self.k)
                + 2.0 * (lam2 - 1.0) * np.cos(2.0 * self.k)
            )
            R = num / den
            T = 1.0 - R
        else:
            raise ValueError(f"Unknown defect type: {self.defect!r}")
        return np.clip(R, 0.0, 1.0), np.clip(T, 0.0, 1.0)

    def occupation_grid(self, positions: np.ndarray, time: float) -> np.ndarray:
        """Vectorised occupation n_t(x,k) for a one-dimensional position grid."""
        positions = np.asarray(positions, dtype=float)
        if positions.ndim != 1:
            raise ValueError("positions must be one-dimensional")
        if time < 0:
            raise ValueError("time must be non-negative")
        N = self.params.subsystem_size
        x = positions[:, None]
        sk = self.sin_k[None, :]
        positive = positions > 0.0
        negative = ~positive
        smax = max(0, int(np.ceil((np.max(np.abs(positions)) + time + 2*N) / (2*N))))
        result = np.zeros((positions.size, self.k.size), dtype=float)
        R, T = self.R[None, :], self.T[None, :]

        for s in range(smax + 1):
            window = ((-x - 2*s*N + time*sk) > 0).astype(float) - (
                (-x - 2*s*N - 2*N + time*sk) > 0
            ).astype(float)
            if np.any(positive):
                result[positive] += T * R**s * window[positive]
            if np.any(negative):
                result[negative] += R**s * window[negative]

        for s in range(smax + 1):
            left = ((x - 2*s*N - time*sk) > 0).astype(float) - (
                (x - 2*s*N - N - time*sk) > 0
            ).astype(float)
            right = ((-x + 2*s*N + time*sk) > 0).astype(float) - (
                (-x + 2*s*N - N + time*sk) > 0
            ).astype(float)
            if np.any(negative):
                result[negative] += R**(s + 1) * left[negative] + R**s * right[negative]
        return np.clip(result, 0.0, 1.0)

    def occupation(self, x: float, time: float) -> np.ndarray:
        return self.occupation_grid(np.array([x], dtype=float), time)[0]

    def density_grid(self, positions: np.ndarray, time: float) -> np.ndarray:
        occ = self.occupation_grid(positions, time)
        return np.sum(occ, axis=1) * self.dk / (2.0*np.pi)

    def density(self, x: float, time: float) -> float:
        return float(self.density_grid(np.array([x]), time)[0])

    def current_flux(self, time: float, position: float = 0.0) -> float:
        """Euler-scale particle flux integral v(k) n_t(position,k)."""
        velocity = 2.0 * self.params.hopping * self.sin_k
        return float(np.sum(velocity * self.occupation(position, time)) * self.dk / (2.0*np.pi))

    def entropy_density_grid(self, positions: np.ndarray, time: float) -> np.ndarray:
        n = np.clip(self.occupation_grid(positions, time), 1e-12, 1.0 - 1e-12)
        h = -n*np.log(n) - (1.0-n)*np.log(1.0-n)
        return np.sum(h, axis=1) * self.dk / (2.0*np.pi)

    def entropy_regions(
        self, time: float, reservoir_margin: float = 100.0, spatial_step: int = 1
    ) -> tuple[float, float]:
        """Integrate Yang–Yang entropy over subsystem and reservoir windows."""
        if spatial_step < 1:
            raise ValueError("spatial_step must be positive")
        N = self.params.subsystem_size
        xmax = max(1, int(np.ceil(time + reservoir_margin)))
        xs = np.arange(-N, xmax + 1, spatial_step, dtype=float)
        local_s = self.entropy_density_grid(xs, time)
        m_sys = (xs >= -N) & (xs <= 0)
        m_res = xs >= 0
        s_sys = float(np.trapezoid(local_s[m_sys], xs[m_sys]))
        s_res = float(np.trapezoid(local_s[m_res], xs[m_res]))
        return s_sys, s_res
