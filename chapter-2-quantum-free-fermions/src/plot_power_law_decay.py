"""Optional consolidated diagnostic for late-time entropy decay.

This script is not the pipeline used to produce thesis Figure 2.5. It uses a
separate diagnostic window (300 < t < 1800), reference-slope guides for the
conformal and hopping defects, and an exponent-informed two-stage baseline
and slope estimate for the density defect. Its generated plots are exploratory
outputs and are not substitutes for the original thesis panels or fit.

The original thesis exports are in entropy-decay/figures/thesis/. The original
per-defect scripts are preserved in archive/original_scripts/.

Run from this directory or any working directory:
    python plot_power_law_decay.py

Outputs are written to ../figures/generated/.
"""

from __future__ import annotations

from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
from threadpoolctl import threadpool_limits

from free_fermion_core import FreeFermionParameters, entropy_series, page_time


PARAMETERS = FreeFermionParameters(
    subsystem_size=80,
    reservoir_size=4096,
    hopping=0.5,
    defect_ratio=0.8,
)
TIME_GRID = np.linspace(1.0, 3000.0, 1000)
REFERENCE_EXPONENTS = {
    "conformal": 1.0,
    "hopping": 0.5,
    "density": 1.0 / 3.0,
}
SCALING_WINDOW = (300.0, 1800.0)
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "entropy-decay" / "figures" / "generated"


def estimate_tail_baseline(entropy: np.ndarray) -> float:
    """Use the late-time pre-revival averaging prescription of the original code."""
    tail = entropy[int(0.85 * len(entropy)) :]
    non_decreasing = np.flatnonzero(np.diff(tail) >= 0.0)
    if non_decreasing.size:
        tail = tail[: non_decreasing[0] + 1]
    if tail.size == 0:
        raise RuntimeError("Could not determine a late-time baseline")
    return float(np.mean(tail))


def estimate_density_baseline(
    times_after_page: np.ndarray, entropy_after_page: np.ndarray
) -> float:
    """Fit S(t) = S_inf + A t^(-1/3) over the original fitting window."""
    i1 = int(0.20 * len(times_after_page))
    i2 = int(0.85 * len(times_after_page))
    if i2 - i1 < 3:
        raise RuntimeError("Insufficient data for the density-defect tail fit")
    x = times_after_page[i1:i2] ** (-1.0 / 3.0)
    slope, intercept = np.polyfit(x, entropy_after_page[i1:i2], 1)
    return float(intercept)


def reference_line(times: np.ndarray, values: np.ndarray, exponent: float) -> np.ndarray:
    """Construct a reference power law anchored at the middle of the window."""
    anchor = len(times) // 2
    if values[anchor] <= 0:
        raise ValueError("Reference line requires a positive anchor value")
    return values[anchor] * (times / times[anchor]) ** (-exponent)


def analyze_defect(defect: str) -> dict:
    times, entropy = entropy_series(defect, PARAMETERS, TIME_GRID)
    t_page = page_time(defect, PARAMETERS)
    post_page = times > t_page
    t_post = times[post_page]
    s_post = entropy[post_page]

    if defect == "density":
        s_infinity = estimate_density_baseline(t_post, s_post)
    else:
        s_infinity = estimate_tail_baseline(entropy)

    delta_s = s_post - s_infinity
    # Non-positive points occur when the finite-time baseline estimate meets
    # the numerical tail.  Do not display a clipped artificial log-scale tail.
    # Keep the displayed data inside the declared scaling window.  This avoids
    # presenting late finite-size/baseline-collapse points as part of the power law.
    window = (
        (t_post > SCALING_WINDOW[0])
        & (t_post < SCALING_WINDOW[1])
        & (delta_s > 1e-12)
    )
    t_plot = t_post[window]
    delta_plot = delta_s[window]

    exponent = REFERENCE_EXPONENTS[defect]
    fitted_exponent = None
    if defect == "density" and t_plot.size >= 4:
        fitted_exponent = float(
            -np.polyfit(np.log(t_plot), np.log(delta_plot), 1)[0]
        )

    reference = reference_line(t_plot, delta_plot, exponent)

    return {
        "defect": defect,
        "times": times,
        "entropy": entropy,
        "page_time": t_page,
        "baseline": s_infinity,
        "post_times": t_plot,
        "delta_entropy": delta_plot,
        "reference": reference,
        "reference_exponent": exponent,
        "fitted_exponent": fitted_exponent,
        "baseline_fit_window": (
            [float(t_post[int(0.20 * len(t_post))]), float(t_post[int(0.85 * len(t_post)) - 1])]
            if defect == "density"
            else None
        ),
    }


def plot_individual(result: dict) -> None:
    defect = result["defect"]
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.loglog(
        result["post_times"],
        result["delta_entropy"],
        label=r"$\Delta S(t)=S(t)-S_{\infty}$",
    )
    ax.loglog(
        result["post_times"],
        result["reference"],
        "--",
        label=rf"reference slope $-{result['reference_exponent']:.3g}$",
    )
    ax.set_xlabel(r"Time $t$")
    ax.set_ylabel(r"$\Delta S(t)$")
    if result["fitted_exponent"] is None:
        title = f"{defect.capitalize()} defect: reference slope"
    else:
        title = (
            f"Density defect: fitted exponent "
            rf"$\alpha={result['fitted_exponent']:.3f}$"
        )
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"{defect}_power_law_decay.pdf")
    fig.savefig(OUTPUT_DIR / f"{defect}_power_law_decay.png", dpi=220)
    plt.close(fig)


def plot_combined(results: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for result in results:
        defect = result["defect"]
        ax.loglog(
            result["post_times"],
            result["delta_entropy"],
            label=f"{defect.capitalize()} defect",
        )
        ax.loglog(
            result["post_times"],
            result["reference"],
            "--",
            alpha=0.8,
            label=f"reference slope $-{result['reference_exponent']:.3g}$",
        )
    ax.set_xlabel(r"Time $t$")
    ax.set_ylabel(r"$\Delta S(t)=S(t)-S_{\infty}$")
    ax.set_title(
        f"Late-time entropy decay in the scaling window "
        f"({SCALING_WINDOW[0]:g} < t < {SCALING_WINDOW[1]:g})"
    )
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "power_law_decay_comparison.pdf")
    fig.savefig(OUTPUT_DIR / "power_law_decay_comparison.png", dpi=220)
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # Use one BLAS thread: these calculations multiply tall eigenvector blocks by small subsystem matrices, and extra threads were slower in local benchmarks.
    with threadpool_limits(limits=1):
        results = [analyze_defect(d) for d in ("conformal", "hopping", "density")]
    for result in results:
        plot_individual(result)
        fitted = result["fitted_exponent"]
        if fitted is not None:
            print(
                f"{result['defect']}: finite-window baseline={result['baseline']:.6g}; "
                f"apparent log-log slope={fitted:.4f} "
                "(baseline estimated assuming t^(-1/3)); "
                f"reference exponent={result['reference_exponent']:.4f}"
            )
        else:
            print(
                f"{result['defect']}: baseline={result['baseline']:.6g}; "
                f"reference exponent={result['reference_exponent']:.4f} "
                "(guide line; not an unconstrained fit)"
            )
    plot_combined(results)

    summary = {
        r["defect"]: {
            "page_time": r["page_time"],
            "baseline_estimate": r["baseline"],
            "reference_exponent": r["reference_exponent"],
            "fitted_exponent": r["fitted_exponent"],
            "fit_window": list(SCALING_WINDOW),
            "baseline_fit_window": r["baseline_fit_window"],
            "baseline_method": (
                "finite-window intercept from S_inf + A t^(-1/3); not an independently validated physical asymptote"
                if r["defect"] == "density"
                else "late-time tail average before first non-decrease"
            ),
            "baseline_reference_exponent_assumed": (1.0 / 3.0 if r["defect"] == "density" else None),
            "fit_interpretation": (
                "two-stage finite-window log-log slope after exponent-informed baseline subtraction; not a wholly unconstrained asymptotic fit"
                if r["fitted_exponent"] is not None
                else "reference slope only; not an unconstrained fit"
            ),
        }
        for r in results
    }
    (OUTPUT_DIR / "analysis_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
