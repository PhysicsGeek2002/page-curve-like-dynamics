# Review of the original scripts

The source archive contains 27 Python scripts and 32 PNG figures. Many files are per-defect variants of the same calculation. The canonical implementation consolidates shared model construction and numerical routines in `../src/`.

## Consolidation map

| Original script family | Canonical replacement | Review outcome |
|---|---|---|
| `Conformal Defect (Power law).py`, `Hopping Defect (Power law).py`, `Density Defect (Power law).py`, `Power law decay.py`, and `Log-Log Plot Hopping Defect.py` | `src/plot_power_law_decay.py` | Optional consolidated diagnostic, not a strict reproduction of thesis Figure 2.5. It uses a separate displayed fit window; the original per-defect scripts remain preserved for provenance. |
| `Comparison of Hydrodynamic and Exact Entropy (Conformal).py`, `(Hopping).py`, `(Density).py`, and `Entropy Comparison.py` | `src/compare_microscopic_hydrodynamic_entropy.py` | Consolidated into one script with a shared microscopic solver and GHD implementation. |
| Exact and GHD density-profile scripts for conformal, hopping, and density defects | `src/plot_density_profiles.py` | Consolidated into one three-defect pipeline. |
| Exact-current and GHD-current scripts, plus particle-number/current diagnostic scripts | `bond_current_series` in `src/free_fermion_core.py`, `src/plot_density_exact_current.py`, and `src/plot_conformal_hydrodynamic_current.py`; original conformal/hopping exact-current and hopping/density GHD plots remain in the archive | Supplementary current diagnostics. The current-dynamics section distinguishes exact bond currents from GHD flux/continuity currents. |

## Specific issue found

`Current vs time Density (Exact).py` uses `2*g_c*Im(C_01)` for the density defect. The density-defect Hamiltonian leaves the junction bond hopping equal to the bulk value `g`; only the two onsite potentials are changed. The current through that bond must therefore use `2*g*Im(C_01)`. The companion `Current vs time Density (all time).py` uses the bulk hopping. The canonical helper accepts the actual bond hopping, and the regression test checks the continuity equation for all three defect Hamiltonians.

This is also a nuance in the supplied thesis chapter: the generic current formula is printed with `g_c`, while the density-defect Hamiltonian immediately preceding it specifies an unchanged bond `g`. The canonical implementation follows the Hamiltonian and continuity equation for the density defect.

## Other review notes

- The original per-defect plotting scripts repeat Hamiltonian setup, parameter values, and numerical loops. These are now centralized.
- Several original current plots appear to be exploratory, discrete-sampling, temporary, or small-time diagnostics. They are preserved but are not presented as final chapter figures.
- `Conformal Defect Exact Comparison (error).png` is preserved under an explicit `DRAFT_ERROR_` filename; it is not a final result.
- The original dense-matrix implementations are retained unchanged in this archive. The canonical entropy calculation uses a tridiagonal eigensolver and the occupied-subsystem block of the propagator to reduce repeated work.
- The canonical GHD transport code uses the full group velocity `2*g*sin(k)`. At the thesis value `g=0.5`, this reduces to `sin(k)`; the explicit `g` dependence is needed when exploring other hopping values.

## Original files preserved

### Python scripts

```text
Conformal Defect (Power law).py
Conformal Defect.py
Comparison of Hydrodynamic and Exact Entropy (Conformal).py
Comparison of Hydrodynamic and Exact Entropy (Density).py
Comparison of Hydrodynamic and Exact Entropy (Hopping).py
Curent vs time Conformal (GHD).py
Current vs time Conformal (Exact).py
Current vs time Density (Exact).py
Current vs time Density (all time).py
Current vs time Hopping (Exact).py
Density Defect (Power law).py
Density Defect.py
Density Plot Conformal (Exact).py
Density Plot Conformal (GHD).py
Density Plot Density (Exact).py
Density Plot Density (GHD).py
Density Plot Hopping (Exact).py
Density Plot Hopping (GHD).py
Entropy Comparison.py
Hopping Defect (Power law).py
Hopping Defect.py
Log-Log Plot Hopping Defect.py
Log-Log Scale Current vs time Conformal (GHD).py
Log-Log Scale Current vs time Density (GHD).py
Log-Log Scale Current vs time Hopping (GHD).py
Particle Number vs time Conformal Defect.py
Power law decay.py
```

## Current calculations and junction-bond convention

For the exact microscopic current, the bond formula uses the hopping magnitude on the actual junction bond:
$$
I(t)=2g_{\mathrm{bond}}\,\mathrm{Im}\,C_{0,1}(t).
$$
Thus $g_{\mathrm{bond}}=g_c$ for conformal and hopping defects, but $g_{\mathrm{bond}}=g$ for the density defect because its junction hopping is unchanged and only the two on-site potentials are modified.

The original hopping-defect exact-current script uses the correct $2g_c$ prefactor. It applies an 11-point moving average to the oscillatory microscopic data for its line plot.

There are two density-defect exact-current scripts with different conventions. The earlier density-defect exact-current script incorrectly multiplies by $2g_c$, even though its Hamiltonian leaves the junction bond at $-g$. Its output marker plot therefore has the wrong overall amplitude by the factor $g_c/g=\lambda$. The later density-defect all-time script correctly uses $2g$ and separates the early-time plateau from the late-time log-log marker plot. The marker-only presentation is intentional: it avoids drawing misleading connecting lines through oscillatory data. Use the latter script as the corrected original density-current calculation.

