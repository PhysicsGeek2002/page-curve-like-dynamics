# Current dynamics

This section collects the **original GHD current plots** for the conformal, hopping, and density defects. The plotted currents show the Page-time plateau and the subsequent defect-dependent decay.

The reference calculations use $g=0.5$, $\lambda=g_c/g=0.8$, reservoir size $N_b=4096$, and subsystem sizes $N=50,100,150$. The vertical dotted lines mark $t_P=2N$ for the reference value $g=0.5$.

## Conformal defect

![Original GHD current for the conformal defect](figures/thesis/conformal-current-flux-ghd.png)

## Hopping defect

![Original GHD current for the hopping defect](figures/thesis/hopping-current-ghd.png)

The dashed $t^{-3/2}$ guide describes the intermediate late-time window shown in this plot. The hopping-defect current is expected to cross over to the $t^{-4/3}$ behaviour in the very-long-time regime.

## Density defect

![Original GHD current for the density defect](figures/thesis/density-current-ghd.png)

The density-defect current follows the $t^{-4/3}$ reference behaviour in the displayed late-time regime.

## Current definitions

The hydrodynamic current is the quasiparticle flux through the junction,

$$
I_{\mathrm{GHD}}(t)=\int_{-\pi}^{\pi}\frac{dk}{2\pi}\,v_k n_t(0,k),
\qquad
v_k=2g\sin k.
$$

The original conformal- and hopping-defect scripts evaluate this flux directly. The archived density-defect calculation obtains the same current from the continuity equation, $I(t)=-dN_S(t)/dt$, using a finite difference of the hydrodynamic subsystem particle number. This numerical differentiation can introduce small discretization features in the curve.

## Exact microscopic current: bond convention

For the exact correlation matrix, the current through the junction bond is

$$
I_{\mathrm{exact}}(t)=2g_{\mathrm{bond}}\,\mathrm{Im}\,C_{0,1}(t),
$$

where $g_{\mathrm{bond}}$ is the magnitude of the actual hopping on the junction bond:

- Conformal defect: $g_{\mathrm{bond}}=g_c$.
- Hopping defect: $g_{\mathrm{bond}}=g_c$.
- Density defect: $g_{\mathrm{bond}}=g$, because the density defect changes the two on-site potentials but leaves the junction hopping unchanged.

The exact-current source scripts are preserved in the original-script archive. In particular, the later density-defect all-time script uses the correct prefactor $2g$. The older density-defect exact-current script incorrectly uses $2g_c$ for that bond; its associated marker plot is retained only as original exploratory material, not as the corrected density-defect current result.
