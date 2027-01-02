# Chapter 2 — Quantum free fermions

This chapter studies a one-dimensional free-fermion chain in which an initially filled subsystem is coupled to an initially empty reservoir through a local defect. The exact microscopic dynamics, obtained from the fermionic correlation matrix, are compared with an Euler-scale generalized-hydrodynamic (GHD) description.

Three junction defects are considered:

- **Conformal defect:** the junction hopping is changed and opposite on-site potentials are added to the two sites adjacent to the junction. Its transmission probability is momentum-independent.
- **Hopping defect:** only the junction hopping is changed, producing momentum-dependent scattering.
- **Density defect:** equal on-site potentials are added to the two junction sites while the junction hopping remains equal to the bulk value.

The figures displayed below are the **original figure exports used in the thesis**. They are not replaced by newly consolidated plotting-script outputs. The corresponding PDF files are available alongside the PNG previews in the `figures/thesis/` directories.

## Density profiles — Figures 2.2–2.4

The exact microscopic profiles retain coherent oscillations and interference near the reflecting boundary. The Euler-scale GHD description captures the ballistic fronts and broad density profiles, while smoothing these microscopic oscillations.

### Conformal defect — Figure 2.2

| Exact microscopic result | Hydrodynamic result |
|:--:|:--:|
| ![Figure 2.2: conformal defect, exact density](density-profiles/figures/thesis/figure-2.2-conformal-exact.png) | ![Figure 2.2: conformal defect, GHD density](density-profiles/figures/thesis/figure-2.2-conformal-ghd.png) |

### Hopping defect — Figure 2.3

| Exact microscopic result | Hydrodynamic result |
|:--:|:--:|
| ![Figure 2.3: hopping defect, exact density](density-profiles/figures/thesis/figure-2.3-hopping-exact.png) | ![Figure 2.3: hopping defect, GHD density](density-profiles/figures/thesis/figure-2.3-hopping-ghd.png) |

### Density defect — Figure 2.4

| Exact microscopic result | Hydrodynamic result |
|:--:|:--:|
| ![Figure 2.4: density defect, exact density](density-profiles/figures/thesis/figure-2.4-density-exact.png) | ![Figure 2.4: density defect, GHD density](density-profiles/figures/thesis/figure-2.4-density-ghd.png) |

## Late-time entropy decay — Figure 2.5

The thesis examines the subsystem entanglement entropy after the Page time and reports the late-time behaviours

$$
S(t)-S_\infty \sim t^{-1},\qquad t^{-1/2},\qquad t^{-1/3},
$$

for the conformal, hopping, and density defects, respectively. The conformal and hopping panels show reference slopes; the density-defect panel displays the fitted exponent reported in the thesis, $0.331$. The original three panels are shown here without substituting a new combined plot or a different fitting window.

| Conformal defect — Figure 2.5(a) | Hopping defect — Figure 2.5(b) | Density defect — Figure 2.5(c) |
|:--:|:--:|:--:|
| ![Figure 2.5a: conformal entropy decay](entropy-decay/figures/thesis/figure-2.5a-conformal.png) | ![Figure 2.5b: hopping entropy decay](entropy-decay/figures/thesis/figure-2.5b-hopping.png) | ![Figure 2.5c: density entropy decay](entropy-decay/figures/thesis/figure-2.5c-density.png) |

For the reference parameters, the Page-time scale is $t_P=2N=160$. The power-law interpretation concerns the late-time regime beyond the Page time; the original thesis plots and their stated fit are retained as the reference result.

## Microscopic and hydrodynamic entropy — Figure 2.6

The exact subsystem entropy is compared with the subsystem and reservoir Yang–Yang entropies calculated from the GHD occupation function.

| Conformal defect — Figure 2.6(a) | Hopping defect — Figure 2.6(b) | Density defect — Figure 2.6(c) |
|:--:|:--:|:--:|
| ![Figure 2.6a: conformal entropy comparison](microscopic-vs-hydrodynamic/figures/thesis/figure-2.6a-conformal.png) | ![Figure 2.6b: hopping entropy comparison](microscopic-vs-hydrodynamic/figures/thesis/figure-2.6b-hopping.png) | ![Figure 2.6c: density entropy comparison](microscopic-vs-hydrodynamic/figures/thesis/figure-2.6c-density.png) |

## Current dynamics

Exact microscopic and GHD current plots are collected for all three defects, showing the Page-time plateau and defect-dependent late-time decay. The current convention and reproduction instructions are documented in [Current dynamics](current-dynamics/README.md).

## Defect Hamiltonians

The defect is located between sites $0$ and $1$. Away from the junction, every nearest-neighbour bond has $h_{i,i+1}=h_{i+1,i}=-g$. The defect-specific matrix elements are:

| Defect | Junction hopping | On-site terms at sites $0,1$ |
|---|---|---|
| Conformal | $h_{0,1}=h_{1,0}=-g_c$ | $h_{0,0}=+\sqrt{g^2-g_c^2}$; $h_{1,1}=-\sqrt{g^2-g_c^2}$ |
| Hopping | $h_{0,1}=h_{1,0}=-g_c$ | $h_{0,0}=h_{1,1}=0$ |
| Density | $h_{0,1}=h_{1,0}=-g$ | $h_{0,0}=h_{1,1}=g_c$ |

Thus, for the density defect, $g_c$ sets the on-site potential and does **not** change the hopping across the junction. This distinction also determines the current prefactor: $2g_c$ for conformal and hopping defects, but $2g$ for the density defect.

The single-particle Hamiltonian is $\hat H=\sum_{i,j}h_{i,j}\hat c_i^\dagger\hat c_j$, with the bulk matrix elements as stated above and the corresponding defect entries in the table.

## Model and numerical method

The bulk single-particle dispersion and group velocity are

$$
E(k)=-2g\cos k,\qquad v_k=2g\sin k.
$$

The initially occupied subsystem has sites $-N+1,\ldots,0$; the reservoir is initially empty. The microscopic correlation matrix evolves as

$$
C(t)=e^{iht}C(0)e^{-iht},
$$

and the von Neumann entropy is computed from the eigenvalues $m_\ell$ of the subsystem-restricted correlation matrix:

$$
S(t)=-\sum_\ell\left[m_\ell\ln m_\ell+(1-m_\ell)\ln(1-m_\ell)\right].
$$

The GHD occupation obeys the ballistic transport equation

$$
\partial_t n_t(x,k)+v_k\partial_x n_t(x,k)=0,
$$

with reflection and transmission at the defect. The Yang–Yang entropy density is integrated over position and momentum to obtain the subsystem and reservoir hydrodynamic entropies.

The consolidated microscopic implementation uses the real-symmetric tridiagonal Hamiltonian structure (`scipy.linalg.eigh_tridiagonal`). For an initially filled subsystem and empty reservoir, the restricted correlation matrix can be evaluated from the subsystem block of the single-particle propagator, avoiding repeated evolution of the full dense correlation matrix.

### Junction current

For the correlation-matrix convention used in the code, the current through a nearest-neighbour bond is

$$
I(t)=2g_{\rm bond}\,\mathrm{Im}C_{0,1}(t),
$$

where $g_{\rm bond}$ is the actual hopping magnitude on that bond. It is $g_c$ for conformal and hopping defects, and remains $g$ for the density defect, whose junction hopping is unchanged.

## Reference parameters

| Parameter | Value |
|---|---:|
| Subsystem size $N$ | 80 |
| Reservoir size $N_b$ | 4096 |
| Bulk hopping $g$ | 0.5 — uniform nearest-neighbour hopping away from the defect |
| Defect scale $g_c$ | 0.4 — junction hopping for conformal/hopping defects; on-site potential for the density defect |
| Defect ratio $\lambda=g_c/g$ | 0.8 |
| Density-profile times | 40, 80, 120, 160, 200, 300 |

## Code and reproduction

The consolidated source code is in `src/`:

- `free_fermion_core.py` — defect Hamiltonians, tridiagonal diagonalization, microscopic entropy, junction current, and Page-time scale.
- `free_fermion_hydrodynamics.py` — defect scattering probabilities, GHD occupations, density, Yang–Yang entropy, and flux current.
- `plot_density_profiles.py` — density profiles for all three defects.
- `plot_power_law_decay.py` — optional consolidated entropy-decay diagnostic; not the thesis Figure 2.5 fitting pipeline.
- `compare_microscopic_hydrodynamic_entropy.py` — exact versus hydrodynamic entropy.
- `plot_conformal_hydrodynamic_current.py` — supplementary conformal-defect GHD current.
- `plot_density_exact_current.py` — corrected exact density-defect junction current.

Install dependencies and run the regression tests from this directory:

```bash
python -m pip install -r requirements-chapter2.txt
python -m pytest -q tests
```

The original thesis plots shown above are kept separate from locally regenerated outputs. Most optional plotting scripts write to a `figures/generated/` directory, which is excluded from the public repository. The corrected density-defect exact-current script writes its reproducible PDF and PNG to `current-dynamics/figures/exact/`, where the generated figure can be reviewed and committed.

## Research context

The thesis identifies Chapter 2 as being based in part on:

Madhumita Saha, Manas Kulkarni, and Abhishek Dhar, “Generalized Hydrodynamic Description of the Page Curve–like Dynamics of a Freely Expanding Fermionic Gas,” *Physical Review Letters* **133**, 230402 (2024). [https://doi.org/10.1103/PhysRevLett.133.230402](https://doi.org/10.1103/PhysRevLett.133.230402)

## Reuse

No open-source licence has been selected for this repository yet. Until one is added, all rights remain with the respective authors/copyright holders. The research paper cited above is included as context, not as a licence for the thesis text or figures.
