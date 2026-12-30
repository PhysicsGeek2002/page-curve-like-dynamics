"""Generate the supplementary conformal-defect GHD current plot."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from free_fermion_core import FreeFermionParameters
from free_fermion_hydrodynamics import FreeFermionHydrodynamics

BASE = dict(reservoir_size=4096, hopping=0.5, defect_ratio=0.8)
SIZES = (50, 100, 150)
TIMES = np.linspace(1.0, 3000.0, 2401)
OUT = Path(__file__).resolve().parents[1] / "current-dynamics" / "figures" / "generated"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    for N in SIZES:
        params = FreeFermionParameters(subsystem_size=N, **BASE)
        hydro = FreeFermionHydrodynamics("conformal", params, momentum_points=4096)
        current = np.array([hydro.current_flux(float(t)) for t in TIMES])
        current[current <= 0.0] = np.nan
        ax.loglog(TIMES, current, label=f"N = {N}")
        page_time = 2.0 * N
        ax.axvline(page_time, linestyle=":", linewidth=1.0, alpha=0.7)
        anchor_t = 1.2 * page_time
        anchor = int(np.argmin(np.abs(TIMES - anchor_t)))
        if np.isfinite(current[anchor]):
            mask = TIMES >= anchor_t
            guide = current[anchor] * (TIMES[mask] / TIMES[anchor])**(-2)
            ax.loglog(TIMES[mask], guide, "--", alpha=0.65)
    ax.set_xlabel("Time t")
    ax.set_ylabel("Hydrodynamic current I(t)")
    ax.set_title("Conformal-defect current from GHD flux")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "conformal_hydrodynamic_current.pdf")
    fig.savefig(OUT / "conformal_hydrodynamic_current.jpg", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
