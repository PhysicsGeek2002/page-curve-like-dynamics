# Page-Curve-Like Dynamics in Integrable Systems

### From Quantum Entanglement to Classical Mutual Information

This repository accompanies my BS–MS thesis in Physics at the **Indian Institute of Science Education and Research (IISER), Pune** (2025–2026). The work compares entropy and correlation dynamics in quantum free-fermion systems and classical hard-rod gases, using microscopic calculations and coarse-grained hydrodynamic descriptions.

**Research supervisors:** Prof. Tridib Sadhu (TIFR Mumbai) and Prof. Sreejith G. J. (IISER Pune).

## Overview

The project asks how far Page-curve-like entropy and correlation dynamics extend beyond quantum entanglement. It studies two complementary settings:

1. **Quantum free fermions:** exact microscopic evolution using correlation matrices, compared with a hydrodynamic description based on quasiparticle occupations and Yang–Yang entropy.
2. **Classical hard-rod gases:** hydrodynamic entropy for point and finite rods, together with microscopic mutual-information calculations for selected classical particle models.

The thesis finds that classical hydrodynamic entropy does not generically reproduce non-monotonic quantum-like behaviour; its evolution depends on the initial conditions. For classical hard rods, the particle-number contribution to mutual information exhibits a rise-and-fall profile. This quantity is a lower bound on the full mutual information because the additional conditional-correlation contribution was not evaluated.

## Repository map

| Section | Contents |
|---|---|
| [Chapter 2 — Quantum free fermions](chapter-2-quantum-free-fermions/README.md) | Microscopic and hydrodynamic descriptions; emphasis on late-time log-log entropy-decay comparisons for conformal, hopping, and density defects. |
| [Chapter 3 — Classical hard rods](chapter-3-classical-hard-rods/README.md) | Point and finite hard rods; hydrodynamic entropy, reservoir configurations, and numerical diagnostics. |
| [Chapter 4 — Mutual information](chapter-4-mutual-information/README.md) | Brownian diffusion, ballistic particles, and finite hard-rod calculations. |
| [Miscellaneous analytical calculations](miscellaneous/README.md) | Supplementary Mathematica work, including defect-scattering expressions and Poisson-sum/asymptotic calculations. |

Each chapter folder contains topic-level folders for figures, source code, and (where relevant) notebooks or diagnostics.

## Methods and tools

The computational work uses Python for numerical calculations and visualisation, with scientific-Python tools such as NumPy, SciPy, Matplotlib, and Numba where appropriate. Mathematica notebooks are used for selected symbolic and analytical calculations.

The final dependency list, parameter choices, and run instructions will be documented alongside the corresponding scripts as each calculation is reviewed.

## Repository status

This is the initial repository structure. The chapter outline is based on the thesis; selected scripts and figures are being added and checked progressively. A calculation should be considered reproducible only when its relevant script, dependencies, input parameters, and run instructions have been documented and tested.

## Attribution and use

This repository accompanies research carried out as part of my BS–MS thesis under the supervision of Prof. Tridib Sadhu and Prof. Sreejith G. J. Please cite the thesis and acknowledge the supervisors when referring to the work. The thesis notes that the research was carried out with the supervisor and co-supervisor; public release of individual research materials should be consistent with any applicable sharing arrangements.

No open-source licence is included at this stage. Reuse permissions will be clarified before a licence is added.
