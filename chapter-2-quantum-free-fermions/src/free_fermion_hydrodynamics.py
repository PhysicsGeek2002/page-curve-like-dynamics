"""Euler-scale free-fermion hydrodynamic occupations and observables."""

from __future__ import annotations

import numpy as np

from free_fermion_core import Defect, FreeFermionParameters


class FreeFermionHydrodynamics:
    """Evaluate the Chapter 2 GHD solution on a discrete momentum grid."""

    def __init__(
        self,
        defect: Defect,
        params: FreeFermionParameters,
        momentum_points: int = 2048,
    ) -> None:
        if momentum_points < 32:
            raise ValueError("momentum_points must be at least 32")
        self.defect = defect
        self.params = params
        self.k = np.linspace(-np.pi, np.pi, momentum_points, endpoint=False)
        self.dk = 2.0 * np.pi / momentum_points
        self.sin_k = np.sin(self.k)
        self.R, self.T = self._scattering_probabilities()

    def _scattering_probabilities(self) -> tuple[np.ndarray, np.ndarray]:
        lam = self.params.defect_ratio
        if self.defect == "conformal":
            R = np.full_like(self.k, 1.0 - lam**2)
            T = np.full_like(self.k, lam**2)
        elif self.defect == "hopping":
            lam2 = lam**2
            denominator = lam**4 + 1.0 - 2.0 * lam2 * np.cos(2.0 * self.k)
            R = (lam2 - 1.0) ** 2 / denominator
            T = 1.0 - R
        elif self.defect == "density":
            lam2 = lam**2
            numerator = lam2 * (lam - 2.0 * np.cos(self.k)) ** 2
            denominator = (
                2.0
                + 2.0 * lam2
                + lam2**2
                - 4.0 * lam**3 * np.cos(self.k)
                + 2.0 * (lam2 - 1.0) * np.cos(2.0 * self.k)
            )
            R = numerator / denominator
            T = 1.0 - R
        else:
            raise ValueError(f"Unknown defect type: {self.defect!r}")

        # Roundoff at isolated momenta can create tiny excursions from [0, 1].
        R = np.clip(R, 0.0, 1.0)
        T = np.clip(T, 0.0, 1.0)
        return R, T

    def occupation_grid(self, positions: np.ndarray, time: float) -> np.ndarray:
        """Return n_t(x,k) for every position in a one-dimensional grid.

        The position dimension is vectorised; this avoids the deeply nested
        Python loops in the original exploratory scripts.
        """
        N = self.params.subsystem_size
        positions = np.asarray(positions, dtype=float)
        if positions.ndim != 1:
            raise ValueError("positions must be one-dimensional")
        if time < 0:
            raise ValueError("time must be non-negative")

        x = positions[:, None]
        sin_k = self.sin_k[None, :]
        positive = positions > 0.0
        negative = ~positive
        ballistic_distance = 2.0 * self.params.hopping * time
        s_max = max(
            0,
            int(
                np.ceil(
                    (np.max(np.abs(positions)) + ballistic_distance + 2 * N)
                    / (2 * N)
                )
            ),
        )
        result = np.zeros((positions.size, self.k.size), dtype=float)
        R = self.R[None, :]
        T = self.T[None, :]
        displacement = ballistic_distance * sin_k

        # Equations for x<0 are branch-resolved: the first image sum applies
        # to k>0, while the two reflected contributions apply to k<0.
        # Assign the measure-zero k=0 grid point to the k>=0 branch.
        negative_position_indices = np.flatnonzero(negative)
        nonnegative_k_indices = np.flatnonzero(self.k >= 0.0)
        negative_k_indices = np.flatnonzero(self.k < 0.0)

        for s in range(s_max + 1):
            window = ((-x - 2 * s * N + displacement) > 0.0).astype(float) - (
                (-x - 2 * s * N - 2 * N + displacement) > 0.0
            ).astype(float)
            if np.any(positive):
                result[positive] += T * R**s * window[positive]
            if negative_position_indices.size and nonnegative_k_indices.size:
                result[np.ix_(negative_position_indices, nonnegative_k_indices)] += (
                    R**s * window
                )[np.ix_(negative_position_indices, nonnegative_k_indices)]

        for s in range(s_max + 1):
            left_window = ((x - 2 * s * N - displacement) > 0.0).astype(float) - (
                (x - 2 * s * N - N - displacement) > 0.0
            ).astype(float)
            right_window = ((-x + 2 * s * N + displacement) > 0.0).astype(float) - (
                (-x + 2 * s * N - N + displacement) > 0.0
            ).astype(float)
            if negative_position_indices.size and negative_k_indices.size:
                index = np.ix_(negative_position_indices, negative_k_indices)
                result[index] += (R ** (s + 1) * left_window)[index]
                result[index] += (R**s * right_window)[index]

        # The branch supports are now explicit. The cap only handles
        # coincident image-boundary points and floating-point roundoff; it is
        # not used to combine the k>0 and k<0 branches over the full grid.
        return np.clip(result, 0.0, 1.0)

    def occupation(self, x: float, time: float) -> np.ndarray:
        return self.occupation_grid(np.array([x], dtype=float), time)[0]

    def density(self, x: float, time: float) -> float:
        occupation = self.occupation(x, time)
        # Periodic trapezoid rule on [-pi, pi): endpoint is not duplicated.
        return float(np.sum(occupation) * self.dk / (2.0 * np.pi))

    def density_grid(self, positions: np.ndarray, time: float) -> np.ndarray:
        """Return the particle density on a one-dimensional spatial grid."""
        occupation = self.occupation_grid(positions, time)
        return np.sum(occupation, axis=1) * self.dk / (2.0 * np.pi)

    def current_flux(self, time: float, position: float = 0.0) -> float:
        """Return the Euler-scale particle flux through a fixed position.

        The tight-binding group velocity is v(k) = 2 g sin(k).  At the
        junction, the hydrodynamic current is the momentum integral of
        v(k) n_t(position, k).
        """
        if time < 0:
            raise ValueError("time must be non-negative")
        velocity = 2.0 * self.params.hopping * self.sin_k
        occupation = self.occupation(position, time)
        return float(np.sum(velocity * occupation) * self.dk / (2.0 * np.pi))

    def entropy_density(self, x: float, time: float) -> float:
        occupation = np.clip(self.occupation(x, time), 1e-12, 1.0 - 1e-12)
        integrand = -occupation * np.log(occupation) - (1.0 - occupation) * np.log(
            1.0 - occupation
        )
        return float(np.sum(integrand) * self.dk / (2.0 * np.pi))

    def entropy_density_grid(self, positions: np.ndarray, time: float) -> np.ndarray:
        occupation = np.clip(self.occupation_grid(positions, time), 1e-12, 1.0 - 1e-12)
        integrand = -occupation * np.log(occupation) - (1.0 - occupation) * np.log(
            1.0 - occupation
        )
        return np.sum(integrand, axis=1) * self.dk / (2.0 * np.pi)

    def entropy_regions(
        self,
        time: float,
        reservoir_margin: float = 100.0,
        spatial_step: int = 1,
    ) -> tuple[float, float]:
        """Integrate hydrodynamic entropy over the subsystem and reservoir window.

        `spatial_step=1` matches the original integer-grid integration.  A larger
        step can be used for quick exploratory runs.
        """
        if spatial_step < 1:
            raise ValueError("spatial_step must be a positive integer")
        N = self.params.subsystem_size
        x_right = max(
            1,
            int(np.ceil(2.0 * self.params.hopping * time + reservoir_margin)),
        )
        xs = np.arange(-N, x_right + 1, spatial_step, dtype=float)
        local_entropy = self.entropy_density_grid(xs, time)
        system_mask = (xs >= -N) & (xs <= 0)
        reservoir_mask = xs >= 0
        s_system = float(np.trapezoid(local_entropy[system_mask], xs[system_mask]))
        s_reservoir = float(
            np.trapezoid(local_entropy[reservoir_mask], xs[reservoir_mask])
        )
        return s_system, s_reservoir
