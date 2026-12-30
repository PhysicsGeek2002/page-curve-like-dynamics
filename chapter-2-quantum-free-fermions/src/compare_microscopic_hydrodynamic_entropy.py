"""Compare exact microscopic and Euler-scale hydrodynamic entropy (Chapter 2)."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from threadpoolctl import threadpool_limits

from free_fermion_core import FreeFermionParameters, entropy_series
from free_fermion_hydrodynamics import FreeFermionHydrodynamics

PARAMS = FreeFermionParameters(80, 4096, 0.5, 0.8)
TIMES = np.linspace(0.0, 1020.0, 160)
MOMENTUM_POINTS = 1024
SPATIAL_STEP = 2
OUT = Path(__file__).resolve().parents[1] / "microscopic-vs-hydrodynamic" / "figures" / "generated"


def compare_one(defect: str) -> None:
    _, exact = entropy_series(defect, PARAMS, TIMES)
    hydro = FreeFermionHydrodynamics(defect, PARAMS, momentum_points=MOMENTUM_POINTS)
    s_sys, s_res = np.empty_like(TIMES), np.empty_like(TIMES)
    for i, t in enumerate(TIMES):
        s_sys[i], s_res[i] = hydro.entropy_regions(float(t), spatial_step=SPATIAL_STEP)

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(TIMES, s_sys, linewidth=2, label=r"System $S_{\rm hydro}^{(S)}$")
    ax.plot(TIMES, s_res, linewidth=2, label=r"Reservoir $S_{\rm hydro}^{(R)}$")
    ax.plot(TIMES, exact, linewidth=2, label=r"Exact microscopic $S(t)$")
    ax.set_xlabel("Time t")
    ax.set_ylabel("Entropy")
    ax.set_title(f"Microscopic and hydrodynamic entropy — {defect} defect")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / f"{defect}_entropy_comparison.pdf")
    fig.savefig(OUT / f"{defect}_entropy_comparison.jpg", dpi=130)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=4):
        for defect in ("conformal", "hopping", "density"):
            print(f"Computing {defect} defect...", flush=True)
            compare_one(defect)


if __name__ == "__main__":
    main()
