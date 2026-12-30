"""Reproduce Chapter 2 log-log entropy-decay plots for all three defects."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from threadpoolctl import threadpool_limits

from free_fermion_core import FreeFermionParameters, entropy_series, page_time

PARAMS = FreeFermionParameters(80, 4096, 0.5, 0.8)
TIMES = np.linspace(1.0, 3000.0, 1000)
REFERENCE = {"conformal": 1.0, "hopping": 0.5, "density": 1.0 / 3.0}
WINDOW = (300.0, 1800.0)
OUT = Path(__file__).resolve().parents[1] / "entropy-decay" / "figures" / "generated"


def _baseline(defect: str, times: np.ndarray, entropy: np.ndarray) -> float:
    if defect == "density":
        i1, i2 = int(0.20 * len(times)), int(0.85 * len(times))
        x = times[i1:i2] ** (-1.0 / 3.0)
        _, intercept = np.polyfit(x, entropy[i1:i2], 1)
        return float(intercept)
    tail = entropy[int(0.85 * len(entropy)):]
    turning = np.flatnonzero(np.diff(tail) >= 0.0)
    if turning.size:
        tail = tail[:turning[0] + 1]
    return float(np.mean(tail))


def analyze(defect: str) -> dict:
    times, entropy = entropy_series(defect, PARAMS, TIMES)
    after_page = times > page_time(defect, PARAMS)
    t, s = times[after_page], entropy[after_page]
    baseline = _baseline(defect, t, s)
    delta = s - baseline
    keep = (t > WINDOW[0]) & (t < WINDOW[1]) & (delta > 1e-12)
    t, delta = t[keep], delta[keep]
    alpha = REFERENCE[defect]
    anchor = len(t) // 2
    guide = delta[anchor] * (t / t[anchor]) ** (-alpha)
    fitted = None
    if defect == "density":
        fitted = float(-np.polyfit(np.log(t), np.log(delta), 1)[0])
    return {
        "defect": defect, "times": t, "delta": delta, "guide": guide,
        "baseline": baseline, "reference_exponent": alpha,
        "fitted_exponent": fitted,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=4):
        results = [analyze(d) for d in ("conformal", "hopping", "density")]

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    summary = {}
    for r in results:
        ax.loglog(r["times"], r["delta"], label=f'{r["defect"].capitalize()} defect')
        ax.loglog(r["times"], r["guide"], "--",
                  label=f'reference slope -{r["reference_exponent"]:.3g}')
        fig1, ax1 = plt.subplots(figsize=(6.2, 4.2))
        ax1.loglog(r["times"], r["delta"], label=r"$\Delta S(t)$")
        ax1.loglog(r["times"], r["guide"], "--",
                   label=f'reference slope -{r["reference_exponent"]:.3g}')
        ax1.set_xlabel("Time t")
        ax1.set_ylabel(r"$\Delta S(t)=S(t)-S_\infty$")
        ax1.set_title(f'{r["defect"].capitalize()} defect')
        ax1.grid(True, which="both", alpha=0.3)
        ax1.legend(frameon=False)
        fig1.tight_layout()
        fig1.savefig(OUT / f'{r["defect"]}_power_law_decay.pdf')
        fig1.savefig(OUT / f'{r["defect"]}_power_law_decay.jpg', dpi=130)
        plt.close(fig1)
        summary[r["defect"]] = {
            "baseline_estimate": r["baseline"],
            "reference_exponent": r["reference_exponent"],
            "fitted_exponent": r["fitted_exponent"],
            "fit_window": list(WINDOW),
            "interpretation": "density: independent log-log fit after fixed t^(-1/3) offset fit"
                if r["defect"] == "density" else "reference guide, not an unconstrained fit",
        }
        print(r["defect"], summary[r["defect"]])

    ax.set_xlabel("Time t")
    ax.set_ylabel(r"$\Delta S(t)=S(t)-S_\infty$")
    ax.set_title(f"Late-time entropy decay ({WINDOW[0]:g} < t < {WINDOW[1]:g})")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "power_law_decay_comparison.pdf")
    fig.savefig(OUT / "power_law_decay_comparison.jpg", dpi=130)
    plt.close(fig)
    (OUT / "analysis_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
