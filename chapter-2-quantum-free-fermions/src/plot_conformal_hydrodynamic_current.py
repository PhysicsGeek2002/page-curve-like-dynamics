"""Generate the supplementary conformal-defect GHD current plot.

The current is evaluated directly as the quasiparticle flux through the defect,
not as a finite-difference derivative of the subsystem particle number.

Run:
    python plot_conformal_hydrodynamic_current.py

Outputs are written to ../figures/generated/.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from free_fermion_core import FreeFermionParameters, page_time
from free_fermion_hydrodynamics import FreeFermionHydrodynamics


BASE_PARAMETERS = dict(reservoir_size=4096, hopping=0.5, defect_ratio=0.8)
SUBSYSTEM_SIZES = (50, 100, 150)
TIMES = np.linspace(1.0, 3000.0, 2401)
MOMENTUM_POINTS = 4096
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "current-dynamics" / "figures" / "generated"


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.0, 4.8))

    for subsystem_size in SUBSYSTEM_SIZES:
        params = FreeFermionParameters(
            subsystem_size=subsystem_size, **BASE_PARAMETERS
        )
        hydro = FreeFermionHydrodynamics(
            "conformal", params, momentum_points=MOMENTUM_POINTS
        )
        current = np.array([hydro.current_flux(float(t)) for t in TIMES])
        current[current <= 0.0] = np.nan
        ax.loglog(TIMES, current, label=rf"$N={subsystem_size}$")

        page_time_value = page_time("conformal", params)
        ax.axvline(page_time_value, linestyle=":", linewidth=1.0, alpha=0.7)

        # Reference guide, anchored just after the Page-time scale.
        anchor_time = 1.2 * page_time_value
        anchor_index = int(np.argmin(np.abs(TIMES - anchor_time)))
        if np.isfinite(current[anchor_index]):
            mask = TIMES >= anchor_time
            reference = current[anchor_index] * (TIMES[mask] / TIMES[anchor_index]) ** -2
            ax.loglog(TIMES[mask], reference, "--", alpha=0.65)

    ax.set_xlabel(r"Time $t$")
    ax.set_ylabel(r"Hydrodynamic current $I(t)$")
    ax.set_title("Conformal-defect current from GHD flux")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "conformal_hydrodynamic_current.pdf")
    fig.savefig(OUTPUT_DIR / "conformal_hydrodynamic_current.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
