# Chapter 2 — Quantum Free Fermions

This chapter studies a one-dimensional free-fermion chain in which an initially filled finite subsystem is coupled to an initially empty reservoir through a local defect. The microscopic dynamics are computed from the single-particle tight-binding Hamiltonian and correlation matrix; generalized hydrodynamics (GHD) provides a complementary Euler-scale description.

Three junctions are considered: a conformal defect with momentum-independent scattering, a hopping defect with momentum-dependent scattering, and a density defect with a local on-site potential.

## Main numerical results

### Late-time entropy decay

The thesis reports approximate late-time power-law behaviours for the conformal, hopping, and density defects, with reference exponents 1, 1/2, and 1/3, respectively. The density-defect analysis gives a fitted exponent close to 0.335 over the finite-time window documented below. For the conformal and hopping cases, dashed curves are reference slopes rather than unconstrained regression fits.

![Three-defect late-time entropy-decay comparison](entropy-decay/figures/generated/power_law_decay_comparison.jpg)

### Microscopic and hydrodynamic entropy

The exact microscopic entropy from the correlation matrix is compared with subsystem and reservoir Yang–Yang entropies from GHD. For the reference parameter set, the hydrodynamic subsystem entropy closely follows the microscopic entanglement entropy for all three defects.

![Conformal defect entropy comparison](microscopic-vs-hydrodynamic/figures/generated/conformal_entropy_comparison.jpg)

### Density profiles

The microscopic density profiles contain coherent oscillations absent from the Euler-scale hydrodynamic prediction, while the broad density fronts and their propagation are reproduced.

![Conformal defect density profiles](density-profiles/figures/generated/conformal_density_profiles.jpg)

## Numerical method

The single-particle Hamiltonian is real, symmetric, and tridiagonal. The implementation uses scipy.linalg.eigh_tridiagonal; the restricted correlation matrix is evaluated from the subsystem block of the single-particle propagator. This reduces each entropy evaluation to an N-by-N Hermitian eigensystem.

The GHD occupation function is propagated along ballistic quasiparticle characteristics with reflection and transmission at the defect. The fermionic Yang–Yang entropy density is integrated over position and momentum.

## Reference parameters

| Parameter | Value |
|---|---:|
| Subsystem size N | 80 |
| Reservoir size Nb | 4096 |
| Bulk hopping g | 0.5 |
| Defect ratio lambda = gc/g | 0.8 |
| Density-profile times | 40, 80, 120, 160, 200, 300 |
| Entropy-comparison interval | 0 to 1020 |
| Late-time scaling window | 300 < t < 1800 |

The GHD entropy comparison uses 1,024 momentum points and spatial step 2 by default. At t = 160, 500, and 1020, this setting was checked against 4,096 momentum points and unit spatial spacing; the relative differences in subsystem and reservoir entropy were below 0.12% for all three defects.

The density-defect power-law plot estimates an offset using a finite-window fit to S(t) = S_infinity + A t^(-1/3). This offset is a plotting extrapolation, not an independently established asymptotic entropy. The fit window and fitted exponent are recorded in entropy-decay/figures/generated/analysis_summary.json.

## Repository contents

- entropy-decay/ — three-defect log-log entropy decay.
- microscopic-vs-hydrodynamic/ — exact versus GHD entropy.
- density-profiles/ — exact and GHD profiles for all three defects.
- current-dynamics/ — supplementary conformal-defect GHD flux current.
- src/ — shared numerical modules and plotting scripts.
- tests/ — regression tests.

## Reproducing the calculations

From the root of the thesis repository:

```bash
python -m pip install -r chapter-2-quantum-free-fermions/requirements-chapter2.txt
cd chapter-2-quantum-free-fermions
python src/plot_power_law_decay.py
python src/compare_microscopic_hydrodynamic_entropy.py
python src/plot_density_profiles.py
python src/plot_conformal_hydrodynamic_current.py
python -m pytest -q tests
```

Generated figures are written to the corresponding figures/generated/ directories.

## Scope and attribution

This chapter accompanies Chapter 2 of my BS–MS thesis, Page-Curve-Like Dynamics in Integrable Systems: From Quantum Entanglement to Classical Mutual Information. The thesis notes that this chapter is based in part on prior work cited there. Please consult the thesis bibliography and acknowledge the research context and supervisors when citing or reusing these results.
