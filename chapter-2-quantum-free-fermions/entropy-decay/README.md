# Late-time entanglement-entropy decay — Figure 2.5

The three files in \`figures/thesis/\` are the original thesis exports for the conformal, hopping, and density defects. They are the reference plots for this section.

The thesis discusses the late-time scaling

$$
S(t)-S_\infty\sim t^{-\alpha},
\qquad \alpha\simeq 1,\;\frac12,\;\frac13,
$$

for the conformal, hopping, and density defects, respectively. The conformal and hopping panels show reference slopes. The density-defect panel displays the fitted exponent $0.331$ reported in the thesis.

For the reference parameters, the Page-time scale is $t_P=2N=160$. The power-law behaviour is discussed for the post-Page-time regime. This repository preserves the original panels and does not replace them with a new combined plot or a different fitting window.

The consolidated source script \`src/plot_power_law_decay.py\` is an **optional diagnostic**, not the pipeline used to produce thesis Figure 2.5. It uses a separate displayed window, $300<t<1800$, and an exponent-informed two-stage baseline/slope estimate for the density defect. Its outputs are local exploratory plots; the thesis exports and original per-defect scripts in \`archive/original_scripts/\` remain the reference material.
