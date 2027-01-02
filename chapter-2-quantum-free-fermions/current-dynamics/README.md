# Current dynamics

This section collects the **original current plots** for the conformal, hopping, and density defects. It separates the exact microscopic bond current from the GHD current so that the two calculations are not conflated.

The reference calculations use $g=0.5$, $\lambda=g_c/g=0.8$, reservoir size $N_b=4096$, and subsystem sizes $N=50,100,150$. The vertical dotted lines mark $t_P=2N$ for the reference value $g=0.5$.

## Exact microscopic current

For the exact correlation matrix, the junction current is

$$
I_{\mathrm{exact}}(t)=2g_{\mathrm{bond}}\,\mathrm{Im}\,C_{0,1}(t),
$$

where the bond hopping is $g_c$ for conformal and hopping defects, but remains $g$ for the density defect.

### Conformal defect

![Exact current for the conformal defect](figures/exact/conformal-current-exact.png)

### Hopping defect

![Exact current for the hopping defect](figures/exact/hopping-current-exact.png)

The hopping-defect source script applies an 11-point moving average to the oscillatory microscopic data for the line plot.

### Density defect — corrected bond prefactor

![Corrected exact current for the density defect](figures/exact/density-current-exact-corrected.png)

[Open the vector PDF version](figures/exact/density-current-exact-corrected.pdf).

The density-defect exact current uses $2g$, not $2g_c$, because its junction bond remains $-g$. The older archived script used the wrong prefactor. The corrected marker-based plot preserves the late-time sampling used to display the oscillatory data.

Generate the corrected full-resolution PDF and PNG with:

~~~bash
python src/plot_density_exact_current.py
~~~

The script writes `density-current-exact-corrected.pdf` and `density-current-exact-corrected.png` into `current-dynamics/figures/exact/`. The PNG can then be committed alongside the original conformal and hopping current figures.

### Hydrodynamic current

The hydrodynamic current is the quasiparticle flux through the junction,

$$
I_{\mathrm{GHD}}(t)=\int_{-\pi}^{\pi}\frac{dk}{2\pi}\,v_k n_t(0,k),
\qquad v_k=2g\sin k.
$$

#### Conformal defect

![Original GHD current for the conformal defect](figures/thesis/conformal-current-flux-ghd.png)

#### Hopping defect

![Original GHD current for the hopping defect](figures/thesis/hopping-current-ghd.png)

The dashed $t^{-3/2}$ guide describes the intermediate late-time window shown in this plot. The hopping-defect current crosses over to $t^{-4/3}$ in the very-long-time regime.

#### Density defect

![Original GHD current for the density defect](figures/thesis/density-current-ghd.png)

The archived density-defect GHD calculation obtains the current from the continuity equation, $I(t)=-dN_S(t)/dt$, using a finite difference of the hydrodynamic subsystem particle number. This is the same current as the junction flux when the left wall is reflecting; numerical differentiation can introduce small discretization features.
