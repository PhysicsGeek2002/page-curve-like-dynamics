"""Compare exact microscopic and Euler-scale hydrodynamic entropy (Chapter 2).

Run:
    python compare_microscopic_hydrodynamic_entropy.py

Three figures are written to ../figures/generated/.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from threadpoolctl import threadpool_limits

from free_fermion_core import FreeFermionParameters, entropy_series
from free_fermion_hydrodynamics import FreeFermionHydrodynamics


PARAMETERS = FreeFermionParameters(
    subsystem_size=80,
    reservoir_size=4096,
    hopping=0.5,
    defect_ratio=0.8,
)
TIMES = np.linspace(0.0, 1020.0, 160)
# This economical grid was checked against 4096 momentum points and unit
# spatial spacing.  Across t=160, 500, and 1020, the system/reservoir entropy
# differences were below 0.12% for all three defects.
MOMENTUM_POINTS = 1024
SPATIAL_STEP = 2
OUTPUT_DIR = (
    Path(__file__).resolve().parents[1] / "microscopic-vs-hydrodynamic" / "figures" / "generated"
)


def compare_one_defect(defect: str) -> None:
    _, exact = entropy_series(defect, PARAMETERS, TIMES)
    hydro = FreeFermionHydrodynamics(defect, PARAMETERS, momentum_points=MOMENTUM_POINTS)
    system_entropy = np.empty_like(TIMES)
    reservoir_entropy = np.empty_like(TIMES)

    for i, time in enumerate(TIMES):
        system_entropy[i], reservoir_entropy[i] = hydro.entropy_regions(float(time), spatial_step=SPATIAL_STEP)

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(
        TIMES,
        system_entropy,
        color="tab:orange",
        linewidth=2.2,
        label=r"System $S_{\mathrm{hydro}}^{(S)}(t)$",
    )
    ax.plot(
        TIMES,
        reservoir_entropy,
        color="tab:green",
        linewidth=2.2,
        label=r"Reservoir $S_{\mathrm{hydro}}^{(R)}(t)$",
    )
    ax.plot(
        TIMES,
        exact,
        color="tab:blue",
        linewidth=2.2,
        label=r"Exact microscopic $S(t)$",
    )
    ax.set_xlabel(r"Time $t$")
    ax.set_ylabel("Entropy")
    ax.set_title(f"Microscopic and hydrodynamic entropy — {defect} defect")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"{defect}_entropy_comparison.pdf")
    fig.savefig(OUTPUT_DIR / f"{defect}_entropy_comparison.png", dpi=220)
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        for defect in ("conformal", "hopping", "density"):
            print(f"Computing {defect} defect comparison...")
            compare_one_defect(defect)


if __name__ == "__main__":
    main()
