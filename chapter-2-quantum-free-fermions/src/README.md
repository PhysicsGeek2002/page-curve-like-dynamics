# Shared Chapter 2 source code

The numerical modules are shared by the chapter's plotting scripts:

- \`free_fermion_core.py\` — defect Hamiltonians, tridiagonal diagonalization, microscopic entropy, junction current, and the ballistic Page-time scale. The \`bond_current_series\` helper uses the actual hopping on the junction bond for each defect.
- \`free_fermion_hydrodynamics.py\` — defect scattering probabilities, Euler-scale occupations using the full group velocity, density, Yang–Yang entropy, and flux current.
- \`plot_power_law_decay.py\` — optional consolidated late-time entropy-decay diagnostic; it is not the thesis Figure 2.5 fitting pipeline.
- \`compare_microscopic_hydrodynamic_entropy.py\` — exact versus hydrodynamic entropy comparison.
- \`plot_density_profiles.py\` — exact and GHD density-profile comparisons.
- \`plot_conformal_hydrodynamic_current.py\` — supplementary conformal-defect GHD current.
- \`plot_density_exact_current.py\` — corrected exact density-defect junction current, using bulk hopping $g$ on the unchanged junction bond.

The exact conformal- and hopping-defect current plots are retained from the original scripts in \`archive/original_scripts/\` and \`archive/original_figures/\`. The current-dynamics README explains the source and convention for all three defects.

Run the scripts from the Chapter 2 directory as shown in the main README. The implementation includes small-chain regression tests.
