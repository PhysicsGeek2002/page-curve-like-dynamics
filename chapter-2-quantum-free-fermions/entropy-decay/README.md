# Late-time entanglement-entropy decay

This section contains the three-defect comparison of the late-time microscopic entanglement entropy. The reference behaviours reported in the thesis are

\[
\Delta S(t)=S(t)-S_\infty\sim t^{-\alpha},
\qquad
\alpha\simeq 1,\;\frac12,\;\frac13
\]

for the conformal, hopping, and density defects, respectively.

The `thesis/` directory preserves the original vector PDFs and PNG previews. The `generated/` directory contains available output figures from the consolidated script, together with a machine-readable analysis summary. PDF outputs are vector figures; JPEG files are lightweight previews.

**Interpretation of the guides and fit:** the conformal and hopping dashed lines are reference slopes, not unconstrained regression fits. For the density defect, the script first estimates the baseline by fitting \(S(t)=S_\infty+A t^{-1/3}\) over an intermediate post-Page-time window and then fits a log-log slope over \(300<t<1800\). The stored run gives an apparent slope of 0.3346 and the thesis labels its corresponding fit as 0.331. Because the baseline stage assumes the reference exponent \(1/3\), the reported slope is a two-stage, exponent-informed finite-window estimate, not a wholly unconstrained asymptotic measurement. The fitted intercept (-0.431938 in the supplied run) is not a validated physical asymptotic entropy. A separate bound-state diagnostic is documented in [`../docs/density-defect-bound-state.md`](../../docs/density-defect-bound-state.md).

Run from the Chapter 2 directory:

```bash
python src/plot_power_law_decay.py
```
