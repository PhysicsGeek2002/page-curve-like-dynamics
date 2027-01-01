# Density-defect bound state and the late-time entropy comparison

## Scope: keep the three calculations separate

There are three distinct objects in this project:

1. **Exact microscopic evolution.** The finite single-particle Hamiltonian is diagonalized and the subsystem correlation matrix is constructed from its propagator. This includes every eigenmode of the Hamiltonian, including any localized bound state. It does not use Poisson summation.
2. **Finite-time GHD.** The main-text image sums are evaluated directly, with the initial phase-space support represented by Heaviside-window differences. This calculation describes propagating scattering modes and does not explicitly add a discrete localized mode.
3. **Analytical late-time asymptotics.** The Poisson-summed Appendix A expressions approximate the image sums at long times. The missing term-by-term support indicators discussed in [`appendix-a-support-indicators.md`](appendix-a-support-indicators.md) concern this analytical reduction. They do not alter either of the two numerical calculations above.

Accordingly, the Appendix A correction does not invalidate the exact microscopic entropy or the direct finite-time GHD image-sum calculation. It is relevant when interpreting the paper's closed-form asymptotic expressions.

## Analytic localized state of the density defect

The density defect places equal onsite potentials `+g_c` on the two sites adjacent to the junction, while retaining the bulk hopping `-g` across that bond. Let the junction lie between sites 0 and 1, and define

\[
q=\frac{g}{g+g_c},\qquad 0<q<1.
\]

An infinite-chain bound-state wavefunction can be chosen as

\[
\phi_j=A(-q)^{-j},\quad j\leq0,
\qquad
\phi_j=-A(-q)^{j-1},\quad j\geq1,
\]

with

\[
A=\sqrt{\frac{1-q^2}{2}}.
\]

It is antisymmetric across the junction and decays exponentially into both sides. Its energy is

\[
E_b=g\left(q+q^{-1}\right)>2g,
\]

so it lies above the propagating band \([-2g,2g]\). Each half-chain contains probability \(1/2\).

For the initial state in this project, the subsystem (left half) is filled and the reservoir is empty. The initial occupation of this bound orbital is therefore

\[
p_b=\sum_{j\leq0}|\phi_j|^2=\frac12.
\]

The bound-only contribution to the subsystem-restricted correlation matrix is rank one. Its nonzero eigenvalue is

\[
\nu_b=p_b\sum_{j\leq0}|\phi_j|^2=\frac14,
\]

and the entropy of this bound-only contribution is

\[
S_b=-\nu_b\log\nu_b-(1-\nu_b)\log(1-\nu_b)
=0.5623351446\ldots.
\]

This is a precisely defined **standalone bound-mode contribution**. Since von Neumann entropy is nonlinear, the entropy of the full correlation matrix is not exactly the sum of the continuum-only entropy and this number. The finite-time spectral diagnostic below reports the nonadditivity rather than assuming it vanishes.

For the Chapter 2 parameters `g=0.5`, `g_c=0.4`, the decay factor is `q=5/9` and the bound-state energy is `E_b=1.1777777778`, above the band edge `1.0`.

## Numerical diagnostic

Run:

```bash
python src/analyze_density_bound_state.py
```

The script uses `N=80`, `N_b=8192`, `g=0.5`, `g_c/g=0.8`, 1024 momentum points for GHD, and a spatial integration step of 4. It computes the exact spectral propagator and separates the isolated eigenmode from the continuum modes before forming the associated restricted correlation matrices. It also evaluates the finite-time GHD image sums directly.

The reproduced diagnostic gives:

| `t` | Exact full `S` | Microscopic continuum-only `S` | Bound-only `S_b` | Finite-time GHD `S` | Exact − GHD | Nonadditivity residual |
|---:|---:|---:|---:|---:|---:|---:|
| 3000 | 10.386901 | 9.858018 | 0.562335 | 9.772221 | 0.614680 | −0.033452 |
| 5000 | 8.776874 | 8.238172 | 0.562335 | 8.170167 | 0.606708 | −0.023633 |
| 7000 | 7.881811 | 7.329788 | 0.562335 | 7.271063 | 0.610748 | −0.010312 |

Here

\[
\delta_{\rm nonadd}=S_{\rm exact}-S_{\rm cont}-S_b.
\]

The exact-minus-GHD gap is close to `0.61` at all three times. The standalone bound-mode entropy is `0.5623`, about 92% of that gap. The rest is resolved in the diagnostic into the difference between the microscopic continuum-only entropy and GHD, together with the nonadditivity residual. The continuum-only/GHD difference decreases over the displayed window, from approximately `0.0858` to `0.0587`.

These calculations support the interpretation that the localized mode accounts for most of the late-time offset between the microscopic and continuum-GHD subsystem entropies. They do **not** prove that the residual is zero in the strict infinite-time limit, nor that the full entropy is exactly `S_GHD + S_b` at finite time.

The finite reservoir is 8192 sites long and the maximum bulk group velocity is `2g=1`; the selected times are below the one-way travel time to the far reservoir boundary, so no boundary-reflected signal can have returned to the subsystem during this window. This reduces concern about a reflected signal from that boundary in the displayed interval, but a convergence study in reservoir size and later time would still be needed for a strict asymptotic statement.

## Consequences for the power-law fit

The existing `0.3346` density-defect exponent is the result of a two-stage, finite-window procedure:

- first, a baseline is estimated by fitting `S(t)=S_inf + A t^(-1/3)` on an intermediate late-time window;
- then a log-log slope is fitted to `S(t)-S_inf` on the declared window `300 < t < 1800`.

Because the baseline-estimation stage already assumes the reference exponent `1/3`, the final `0.3346` is not a wholly unconstrained exponent determination. Its associated fitted intercept (`-0.431938` in the reported run) should not be identified with the physical asymptotic entropy. In particular, it is not consistent with the positive standalone bound-mode contribution above.

Using the analytic bound-only value `S_b` as a fixed baseline on the larger-reservoir microscopic data from `t=3000` to `7000` gives an effective slope around `0.348`, not yet `1/3`. This is a finite-time observation, not evidence against the asymptotic prediction: the available microscopic time window is still limited, and the strict long-time regime may require later times and a careful reservoir-size study.

The thesis's `0.331` value and the reproduction script's `0.3346` should therefore be described as finite-window estimates associated with their baseline procedures, not as a definitive asymptotic exponent measurement.

## What is and is not changed

- The exact microscopic correlation-matrix calculations are retained unchanged.
- The direct finite-time GHD image-sum equations are retained; no Poisson-summed formula is substituted into them.
- The Appendix A support-indicator correction is documented separately.
- The discrete density-defect bound mode is now quantified by an independent analytic expression and a reproducible spectral diagnostic.
- The generated thesis figures are not silently altered by adding `S_b` to GHD. Such a correction should only be introduced after a full convergence and derivation study.
