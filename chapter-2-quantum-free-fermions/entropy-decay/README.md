# Late-time entanglement-entropy decay

This section contains the three-defect comparison of late-time microscopic entanglement entropy. The thesis reports approximate reference behaviours \(\Delta S(t)=S(t)-S_\infty\sim t^{-\alpha}\), with \(\alpha\simeq 1,1/2,1/3\) for conformal, hopping, and density defects, respectively.

The conformal and hopping dashed lines are reference slopes, not unconstrained numerical regression fits. For the density defect, the offset is estimated using a finite-window fit to \(S(t)=S_\infty+A t^{-1/3}\), after which the log-log exponent is fitted. This is a finite-window extrapolation; the offset is not presented as an independently established asymptotic entropy.

Original thesis plots are retained in `figures/thesis/`. Regenerated PDF figures, JPEG previews, and the analysis summary are in `figures/generated/`.

Run from the Chapter 2 directory: `python src/plot_power_law_decay.py`.
