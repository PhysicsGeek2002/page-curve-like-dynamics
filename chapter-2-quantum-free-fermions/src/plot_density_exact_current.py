"""Reproduce the exact microscopic density-defect junction current.

The density defect changes the two junction on-site potentials, not the
junction hopping. Therefore the current prefactor is 2*g, not 2*g_c.

Run from the Chapter 2 directory:
    python src/plot_density_exact_current.py

The corrected full-resolution PDF and PNG are written to
current-dynamics/figures/exact/.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from free_fermion_core import FreeFermionParameters, bond_current_series


BASE_PARAMETERS = dict(
    reservoir_size=4096,
    hopping=0.5,
    defect_ratio=0.8,
)
SUBSYSTEM_SIZES = (50, 100, 150)
TIME_MIN = 1.0
TIME_MAX = 3000.0
REFERENCE_EXPONENT = 4.0 / 3.0
OUTPUT_DIR = (
    Path(__file__).resolve().parents[1]
    / "current-dynamics"
    / "figures"
    / "exact"
)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    colors = ("C0", "C1", "C2")
    markers = ("o", "^", "D")
    fig, (ax_early, ax_late) = plt.subplots(
        1, 2, figsize=(11, 4.8), sharey=True
    )

    for color, marker, subsystem_size in zip(
        colors, markers, SUBSYSTEM_SIZES
    ):
        params = FreeFermionParameters(
            subsystem_size=subsystem_size, **BASE_PARAMETERS
        )
        page_time = 2.0 * params.subsystem_size
        early_times = np.linspace(TIME_MIN, 1.1 * page_time, 150)
        decades = np.log10(
            [max(TIME_MIN, 0.9 * page_time), TIME_MAX]
        )
        n_markers = max(24, int(18 * (decades[1] - decades[0])))
        late_times = np.geomspace(
            max(TIME_MIN, 0.9 * page_time), TIME_MAX, n_markers
        )
        times = np.unique(np.concatenate((early_times, late_times)))
        _, signed_current = bond_current_series("density", params, times)
        current = np.clip(np.abs(signed_current), 1e-14, None)

        early_mask = times <= 1.1 * page_time
        ax_early.plot(
            times[early_mask], current[early_mask],
            color=color, linewidth=2.0, label=f"N={subsystem_size}"
        )
        ax_early.axvline(
            page_time, color=color, linestyle=":", linewidth=1.2, alpha=0.9
        )

        late_mask = times >= 0.9 * page_time
        late_t = times[late_mask]
        late_i = current[late_mask]
        ax_late.scatter(
            late_t, late_i, s=22, facecolors="none", edgecolors=color,
            marker=marker, linewidths=1.2, label=f"N={subsystem_size}"
        )
        ax_late.axvline(
            page_time, color=color, linestyle=":", linewidth=1.2, alpha=0.9
        )

        anchor_time = 1.2 * page_time
        anchor_index = int(np.argmin(np.abs(late_t - anchor_time)))
        guide_times = np.array([TIME_MIN, TIME_MAX])
        guide = late_i[anchor_index] * (
            guide_times / anchor_time
        ) ** (-REFERENCE_EXPONENT)
        ax_late.plot(
            guide_times, guide, linestyle="--", color=color, alpha=0.9
        )

    ax_early.set_xscale("linear")
    ax_early.set_yscale("log")
    ax_early.set_xlim(0, max(500, int(2.2 * max(SUBSYSTEM_SIZES))))
    ax_early.set_xlabel(r"Time $t$ (linear)")
    ax_early.set_ylabel(r"Exact current $|I(t)|$ (log scale)")
    ax_early.set_title(r"Plateau region ($t\lesssim 2N$)")
    ax_early.grid(True, linestyle=":", alpha=0.35)
    ax_early.legend(frameon=False)

    ax_late.set_xscale("log")
    ax_late.set_yscale("log")
    ax_late.set_xlim(TIME_MIN, TIME_MAX)
    ax_late.set_ylim(1e-3, 2.0)
    ax_late.set_xlabel(r"Time $t$ (log scale)")
    ax_late.set_title(
        r"Late-time decay ($\propto t^{-4/3}$ after $t_P=2N$)"
    )
    ax_late.grid(True, which="both", linestyle=":", alpha=0.35)
    ax_late.legend(frameon=False, loc="upper right")

    fig.suptitle(
        r"Exact $I(t)$ — Density defect (junction hopping remains $g$)",
        y=1.03,
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "density-current-exact-corrected.pdf",
        bbox_inches="tight",
    )
    fig.savefig(
        OUTPUT_DIR / "density-current-exact-corrected.png",
        dpi=220,
        bbox_inches="tight",
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
