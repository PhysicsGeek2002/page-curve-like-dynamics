# Review of the original scripts

The source archive contains 27 Python scripts and 32 PNG figures. Many files are per-defect variants of the same calculation. The canonical implementation consolidates shared model construction and numerical routines in `../src/`.

## Consolidation map

| Original script family | Canonical replacement | Review outcome |
|---|---|---|
| `Conformal Defect (Power law).py`, `Hopping Defect (Power law).py`, `Density Defect (Power law).py`, `Power law decay.py`, and `Log-Log Plot Hopping Defect.py` | `src/plot_power_law_decay.py` | Consolidated into one analysis/plotting pipeline. The thesis's conformal and hopping lines are reference slopes; only the density panel reports a fitted exponent. |
| `Comparison of Hydrodynamic and Exact Entropy (Conformal).py`, `(Hopping).py`, `(Density).py`, and `Entropy Comparison.py` | `src/compare_microscopic_hydrodynamic_entropy.py` | Consolidated into one script with a shared microscopic solver and GHD implementation. |
| Exact and GHD density-profile scripts for conformal, hopping, and density defects | `src/plot_density_profiles.py` | Consolidated into one three-defect pipeline. |
| Exact-current and GHD-current scripts, plus particle-number/current diagnostic scripts | `src/plot_conformal_hydrodynamic_current.py` plus `bond_current` in `src/free_fermion_core.py` | Ancillary diagnostics. Current plots are not part of the main thesis figures 2.2–2.6 supplied for this review. |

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


## GHD phase-space support correction

The original scripts evaluated both \(x<0\) momentum-branch expressions over the full signed momentum grid and then clipped the combined array to \([0,1]\). The canonical implementation now applies the first image sum on \(k\geq0\) and the reflected terms on \(k<0\), following the branch decomposition in the paper's main-text equation. The final cap remains only as a safeguard for coincident image-boundary grid points and floating-point effects.

The Poisson-summed Appendix A expression (A20) also requires a separate indicator on each exponential term. The finite image-sum implementation already expresses the occupied support through Heaviside-window differences; it does not evaluate the uncorrected Poisson-summed closed form. See `../docs/appendix-a-support-indicators.md`.

For the thesis parameter set, the branch-resolved occupations agree with the previously clipped implementation on the Chapter 2 spatial domain and reference time grid. The microscopic correlation-matrix calculation and its density-defect fitted exponent are independent of this GHD correction.
