# Chapter 2 — Quantum Free Fermions: Microscopic and Hydrodynamic Description

This project contains the numerical work for Chapter 2 of the thesis. It studies a one-dimensional free-fermion chain in which an initially filled subsystem is coupled to an initially empty reservoir through a local defect. The chapter compares the exact microscopic correlation-matrix description with an Euler-scale generalized-hydrodynamic (GHD) description.

Three junction defects are considered:

- **Conformal defect:** the junction hopping is changed and opposite on-site potentials are added to the two sites adjacent to the junction. Its transmission probability is momentum-independent.
- **Hopping defect:** only the junction hopping is changed, producing momentum-dependent scattering.
- **Density defect:** equal on-site potentials are added to the two junction sites while the junction hopping remains equal to the bulk value.

## Main Chapter 2 results

### Density profiles — Figures 2.2–2.4

The exact microscopic profiles and the GHD predictions are compared for all three defects. GHD captures the ballistic fronts and broad density profile; coherent oscillations and interference near the reflecting boundary are visible in the microscopic calculation but are smoothed out by the Euler-scale description.

![Conformal-defect density profiles](density-profiles/figures/generated/conformal_density_profiles.jpg)

The corresponding thesis figure exports are retained as PDFs and PNG previews in `density-profiles/figures/thesis/`.

### Late-time entropy decay — Figure 2.5

The thesis reports the late-time scaling

\[
S(t)-S_{\infty}\sim t^{-1},\qquad t^{-1/2},\qquad t^{-1/3},
\]

for the conformal, hopping, and density defects, respectively. The conformal and hopping curves in the thesis use reference slopes. The density-defect panel reports a fitted exponent of 0.331. The current reproduction script first estimates the baseline using a finite-window fit of \(S(t)=S_{\infty}+A t^{-1/3}\), then fits a log-log slope over \(300<t<1800\). The resulting 0.3346 is therefore a two-stage, exponent-informed finite-window estimate, not a wholly unconstrained measurement of the asymptotic exponent. Its fitted intercept (-0.431938 in the supplied run) is not a validated physical value of \(S_\infty\). The density-defect localized mode and a late-time comparison are discussed below and in [`docs/density-defect-bound-state.md`](docs/density-defect-bound-state.md).

![Late-time entropy decay](entropy-decay/figures/generated/power_law_decay_comparison.jpg)

### Note on the Poisson-summed Appendix A expressions

A support-indicator omission was identified in the Poisson-summed asymptotic expression printed as Eq. (A20) of the reference paper. With

\[
 u_1=-x+t\sin k,\qquad u_2=-x-2N+t\sin k=u_1-2N,
\]

the supported expression is

\[
 n_t(x>0,k)\simeq \frac{T_k}{\log R_k}
 \left[
 R_k^{u_1/(2N)}\,\Theta(u_1)
 -R_k^{u_2/(2N)}\,\Theta(u_2)
 \right].
\]

Each Poisson-summed term carries its own indicator. In particular, when \(0<u_1\leq2N\), only the first term contributes; the compact factorized form printed after Eq. (A20) is valid only when both supports are active (\(u_2>0\)). The analogous support condition must be retained term by term in the other Poisson-summed expressions.

The repository's canonical GHD routine does **not** evaluate the uncorrected Poisson-summed closed form. It evaluates the finite image sums from the main-text phase-space solution, where the initial-state support is already represented by differences of Heaviside functions. The code also applies the two \(x<0\) contributions only on their corresponding momentum branches. This makes the branch structure explicit rather than relying on the final occupation cap to reconcile terms evaluated outside their momentum domains.

This correction does not alter the microscopic correlation-matrix calculation or the entropy-decay fit in `src/plot_power_law_decay.py`; that calculation is independent of the GHD occupation formula. For the thesis parameters, the branch-resolved GHD implementation was compared with the archived clipped implementation over the Chapter 2 spatial domain at selected reference times; the sampled occupations agree to numerical precision. The previously generated microscopic entropy result is therefore retained. The derivation itself is not reproduced in full here; this note records the support correction and its implementation consequences.

See [`docs/appendix-a-support-indicators.md`](docs/appendix-a-support-indicators.md) for the standalone technical note.

### Density-defect bound state and late-time entropy offset

The density defect also supports a localized single-particle bound state above the bulk continuum. With \(q=g/(g+g_c)\), its energy is \(E_b=g(q+q^{-1})\), and half of its probability lies on each side of the junction. For the initially filled left subsystem, the bound-only contribution to the restricted correlation matrix has eigenvalue \(1/4\), corresponding to a standalone binary entropy of \(S_b=0.562335\) nats. The exact microscopic evolution includes this mode automatically; the continuum-scattering GHD occupation does not explicitly include it.

A spectral diagnostic compares the exact full entropy, the entropy after removing the isolated mode from the propagator, the bound-only correlation contribution, and the finite-time GHD entropy. For \(t=3000,5000,7000\), the exact-minus-GHD subsystem entropy gap is approximately \(0.61\), while the standalone bound-only entropy is \(0.5623\). The bound mode therefore accounts for most, but not all, of the observed gap in this window. The full entropy is not exactly additive: the script reports the nonadditivity residual rather than assuming \(S_{\rm exact}=S_{\rm continuum}+S_b\).

Reproduce the diagnostic with:

```bash
python src/analyze_density_bound_state.py
```

This is evidence for a discrete-mode contribution to the late-time offset, not a proof of the strict infinite-time limit. The remaining continuum/GHD difference and reservoir/time convergence still require care. See [`docs/density-defect-bound-state.md`](docs/density-defect-bound-state.md) and the generated data in `analysis/`.

### Microscopic and hydrodynamic entropy — Figure 2.6

The exact subsystem entropy is compared with the subsystem and reservoir Yang–Yang entropies computed from the GHD occupation function. The hydrodynamic curves provide a coarse-grained description of the microscopic entropy dynamics for each defect.

![Conformal-defect entropy comparison](microscopic-vs-hydrodynamic/figures/generated/conformal_entropy_comparison.jpg)

### Supplementary current calculation

The `current-dynamics/` folder contains an additional conformal-defect GHD flux plot. It is useful supporting material, but it is not one of the main figures numbered 2.2–2.6 in the supplied Chapter 2 PDF.

## Model and numerical method

The bulk single-particle dispersion and group velocity are

\[
E(k)=-2g\cos k,\qquad v_k=2g\sin k.
\]

The initially occupied subsystem has sites \(-N+1,\ldots,0\); the reservoir is initially empty. The microscopic correlation matrix evolves as

\[
C(t)=e^{iht}C(0)e^{-iht},
\]

and the von Neumann entropy is computed from the eigenvalues \(m_\ell\) of the subsystem-restricted correlation matrix:

\[
S(t)=-\sum_\ell\left[m_\ell\ln m_\ell+(1-m_\ell)\ln(1-m_\ell)\right].
\]

The GHD occupation obeys \(\partial_t n_t(x,k)+v_k\partial_x n_t(x,k)=0\), with reflection and transmission at the defect. For positions to the left of the junction, the finite image sums are evaluated on their stated momentum branches: the first sum on \(k\geq0\), with the zero-momentum grid point assigned to that branch by convention, and the reflected terms on \(k<0\). The Heaviside differences in the image sums enforce the support of the initially occupied interval term by term. The Yang–Yang entropy density is integrated over position and momentum to obtain the subsystem and reservoir hydrodynamic entropies.

The implementation uses the real-symmetric tridiagonal Hamiltonian structure (`scipy.linalg.eigh_tridiagonal`). Because the initial state is a filled subsystem and an empty reservoir, the restricted correlation matrix can be evaluated from the subsystem block of the single-particle propagator. This avoids constructing and evolving the full dense correlation matrix at every time point.

### Defect-dependent junction current

For the correlation-matrix convention used here, the current through a nearest-neighbour bond is

\[
I(t)=2\,g_{\mathrm{bond}}\,\operatorname{Im} C_{0,1}(t),
\]

where \(g_{\mathrm{bond}}\) is the actual hopping magnitude on that bond. It is \(g_c\) for conformal and hopping defects, but it remains \(g\) for the density defect. The thesis's displayed current expression uses \(g_c\); the density-defect Hamiltonian in Eq. (2.10), however, leaves the junction hopping at \(g\). The implementation follows the Hamiltonian and the continuity equation for that case.

## Reference parameters

The microscopic-versus-hydrodynamic comparison in the thesis uses:

| Parameter | Value |
|---|---:|
| Subsystem size \(N\) | 80 |
| Reservoir size \(N_b\) | 4096 |
| Bulk hopping \(g\) | 0.5 |
| Defect ratio \(\lambda=g_c/g\) | 0.8 |
| Density-profile times | 40, 80, 120, 160, 200, 300 |

The plotting scripts keep these parameters near the top of each file. They can be changed to explore other system sizes or defect strengths. The GHD transport code uses the full group velocity \(2g\sin k\), rather than assuming \(g=0.5\).

## Repository layout

- `src/free_fermion_core.py` — defect Hamiltonians, tridiagonal diagonalization, microscopic entropy, junction current, and ballistic time scale.
- `src/free_fermion_hydrodynamics.py` — defect scattering probabilities, GHD occupations, density, Yang–Yang entropy, and flux current.
- `src/plot_density_profiles.py` — exact/GHD density profiles for all three defects.
- `src/plot_power_law_decay.py` — three-defect entropy decay and fit summary.
- `src/compare_microscopic_hydrodynamic_entropy.py` — exact versus hydrodynamic entropy.
- `src/plot_conformal_hydrodynamic_current.py` — supplementary conformal-defect GHD current.
- `src/density_defect_bound_state.py` and `src/analyze_density_bound_state.py` — analytic bound-state properties and exact/continuum/GHD late-time diagnostic.
- `density-profiles/`, `entropy-decay/`, `microscopic-vs-hydrodynamic/`, `current-dynamics/` — thesis figure exports and available reproduction outputs.
- `archive/original_scripts/`, `archive/original_figures/` — copies of the original exploratory material supplied for this review. These are preserved as an archive, not used as the canonical implementation.
- `tests/` — small-system regression tests, including direct dense-evolution comparisons, continuity checks, and the density-defect bound-state spectrum.
- `analysis/` — reproducible JSON and CSV output from the density-defect bound-state diagnostic.

## Installation and reproduction

Use Python 3.10 or newer. From this directory:

```bash
python -m pip install -r requirements-chapter2.txt
python -m pytest -q tests
```

Generate the main figure sets with:

```bash
python src/plot_density_profiles.py
python src/plot_power_law_decay.py
python src/compare_microscopic_hydrodynamic_entropy.py
```

Generate the supplementary current plot with:

```bash
python src/plot_conformal_hydrodynamic_current.py
```

The scripts save PDF and PNG outputs into the relevant `figures/generated/` directories. The full entropy-decay calculation uses a 4,176-site single-particle Hamiltonian and 1,000 time points; depending on the machine, it can take several minutes. The plotting scripts limit BLAS to one thread because local benchmarks found that additional BLAS threads slowed the small-subsystem matrix operations.

## Validation status and limitations

The included tests check the three Hamiltonian constructions, normalization of scattering probabilities, the initial state, equivalence of the optimized entropy routine to an independent full-matrix calculation on small chains, the defect-dependent current through the continuity equation, the GHD transport scaling with \(g\), and the ballistic time scale. The tests run quickly on a laptop.

The full-resolution entropy-decay job was not completed as part of this packaging pass. The repository therefore preserves the available figure outputs and provides scripts to regenerate them, but the final full-size plots should be rerun on the machine used for the public release before describing the entire pipeline as freshly reproduced. The archived original scripts also contain exploratory variants and should not be treated as equally vetted implementations; see `archive/source_review.md`.

## Research context

The thesis identifies Chapter 2 as being based in part on:

Madhumita Saha, Manas Kulkarni, and Abhishek Dhar, “Generalized Hydrodynamic Description of the Page Curve–like Dynamics of a Freely Expanding Fermionic Gas,” *Physical Review Letters* **133**, 230402 (2024). [https://doi.org/10.1103/PhysRevLett.133.230402](https://doi.org/10.1103/PhysRevLett.133.230402)

The bibliography entry in the supplied thesis draft labels this journal incorrectly; the DOI above is the journal record to cite.

## Reuse

No open-source license has been selected for this repository yet. Until one is added, all rights remain with the respective authors/copyright holders. The research paper cited above is included as context, not as a license for the thesis text or its figures.
