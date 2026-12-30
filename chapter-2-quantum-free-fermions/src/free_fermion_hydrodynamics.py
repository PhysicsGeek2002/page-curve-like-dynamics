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

    def occupation(self, x: float, time: float) -> np.ndarray:
        """Return the phase-space occupation n_t(x,k) at one position."""
        N = self.params.subsystem_size
        if time < 0:
            raise ValueError("time must be non-negative")
        theta = lambda y: (y > 0.0).astype(float)
        smax = max(0, int(np.ceil((abs(x) + time + 2 * N) / (2 * N))))
        n = np.zeros_like(self.k)

        if x > 0:
            for s in range(smax + 1):
                window = (
                    theta(-x - 2*s*N + time*self.sin_k)
                    - theta(-x - 2*s*N - 2*N + time*self.sin_k)
                )
                n += self.T * self.R**s * window
        else:
            for s in range(smax + 1):
                window = (
                    theta(-x - 2*s*N + time*self.sin_k)
                    - theta(-x - 2*s*N - 2*N + time*self.sin_k)
                )
                n += self.R**s * window
            for s in range(smax + 1):
                left = (
                    theta(x - 2*s*N - time*self.sin_k)
                    - theta(x - 2*s*N - N - time*self.sin_k)
                )
                right = (
                    theta(-x + 2*s*N + time*self.sin_k)
                    - theta(-x + 2*s*N - N + time*self.sin_k)
                )
                n += self.R**(s + 1) * left + self.R**s * right
        return np.clip(n, 0.0, 1.0)

    def occupation_grid(self, positions: np.ndarray, time: float) -> np.ndarray:
        """Vectorised occupation over a spatial grid."""
        positions = np.asarray(positions, dtype=float)
        if positions.ndim != 1:
            raise ValueError("positions must be one-dimensional")
        return np.stack([self.occupation(float(x), time) for x in positions])

    def density(self, x: float, time: float) -> float:
        return float(np.sum(self.occupation(x, time)) * self.dk / (2.0*np.pi))

    def density_grid(self, positions: np.ndarray, time: float) -> np.ndarray:
        occ = self.occupation_grid(positions, time)
        return np.sum(occ, axis=1) * self.dk / (2.0*np.pi)

    def current_flux(self, time: float, position: float = 0.0) -> float:
        """Euler-scale particle flux integral v(k) n_t(position,k)."""
        velocity = 2.0 * self.params.hopping * self.sin_k
        return float(np.sum(velocity * self.occupation(position, time)) * self.dk / (2.0*np.pi))

    def entropy_density(self, x: float, time: float) -> float:
        n = np.clip(self.occupation(x, time), 1e-12, 1.0 - 1e-12)
        h = -n*np.log(n) - (1.0-n)*np.log(1.0-n)
        return float(np.sum(h) * self.dk / (2.0*np.pi))

    def entropy_regions(
        self, time: float, reservoir_margin: float = 100.0, spatial_step: int = 1
    ) -> tuple[float, float]:
        """Integrate Yang–Yang entropy over subsystem and reservoir windows."""
        if spatial_step < 1:
            raise ValueError("spatial_step must be positive")
        N = self.params.subsystem_size
        xmax = max(1, int(np.ceil(time + reservoir_margin)))
        xs = np.arange(-N, xmax + 1, spatial_step, dtype=float)
        local_s = np.array([self.entropy_density(float(x), time) for x in xs])
        m_sys = (xs >= -N) & (xs <= 0)
        m_res = xs >= 0
        s_sys = float(np.trapezoid(local_s[m_sys], xs[m_sys]))
        s_res = float(np.trapezoid(local_s[m_res], xs[m_res]))
        return s_sys, s_res
