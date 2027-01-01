# Shared Chapter 2 source code

The numerical modules are shared by the chapter's plotting scripts:

- `free_fermion_core.py` — defect Hamiltonians, tridiagonal diagonalization, microscopic entropy, defect-dependent bond current, and the ballistic Page-time scale.
- `free_fermion_hydrodynamics.py` — defect scattering probabilities, Euler-scale occupations using the full group velocity, density, Yang–Yang entropy, and flux current.
- `plot_power_law_decay.py` — late-time entropy-decay plots and fit summary.
- `compare_microscopic_hydrodynamic_entropy.py` — exact versus hydrodynamic entropy comparison.
- `plot_density_profiles.py` — exact and GHD density-profile comparisons.
- `plot_conformal_hydrodynamic_current.py` — supplementary conformal-defect GHD current.
- `density_defect_bound_state.py` — analytic localized-mode properties and finite-chain spectral check.
- `analyze_density_bound_state.py` — exact/continuum/GHD late-time entropy diagnostic.

Run the scripts from the Chapter 2 directory as shown in its main README. The implementation is tested with small chains before the larger reference-parameter runs.
