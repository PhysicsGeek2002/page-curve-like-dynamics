# Support indicators in the Poisson-summed GHD expressions

## Correction to the printed Eq. (A20)

The Poisson-summed terms inherit support restrictions from the initially occupied phase-space interval. Those restrictions must remain attached to each term; they cannot be dropped before subtracting the terms.

For the expression shown as Eq. (A20), define

\[
 u_1=-x+t\sin k,\qquad u_2=-x-2N+t\sin k=u_1-2N.
\]

The supported form is

\[
 n_t(x>0,k)\simeq \frac{T_k}{\log R_k}
 \left[
 R_k^{u_1/(2N)}\Theta(u_1)
 -R_k^{u_2/(2N)}\Theta(u_2)
 \right].
\tag{A20 corrected}
\]

Here \(\Theta(u)\) is the indicator of the corresponding allowed support (the convention at the boundary is immaterial to continuum integrals). The two indicators are not interchangeable: \(u_2=u_1-2N\). Thus:

- if \(u_1\leq0\), neither term contributes;
- if \(0<u_1\leq2N\), only the first term contributes;
- if \(u_1>2N\), both terms contribute and the compact factorized expression can be recovered.

The factorized expression is therefore not a globally valid replacement for the supported difference. The same principle applies to the corresponding terms in the other Poisson-summed asymptotic expressions: each term retains the indicator associated with its own phase-space argument.

## Consequence for the code

The canonical implementation in `src/free_fermion_hydrodynamics.py` evaluates the finite image sums from the main-text phase-space equations rather than substituting the Poisson-summed asymptotic expression. Its differences of Heaviside functions already encode the initial interval's spatial support. The `x<0` formula is also branch-resolved explicitly:

- the first image sum is evaluated for \(k\geq0\) (the single grid point \(k=0\) is assigned to this branch by convention);
- the two reflected contributions are evaluated for \(k<0\).

This avoids evaluating both momentum branches across the full momentum grid and then relying on a global cap to restore a fermionic occupation. A final bound safeguard remains for coincident image-boundary grid points and floating-point effects.

## Scope of the correction

The exact microscopic correlation-matrix evolution and the resulting microscopic entropy are independent of the GHD occupation formula. In particular, the run of `src/plot_power_law_decay.py` and its density-defect fitted exponent are not changed by this correction.

For the reference parameters \(N=80\), \(N_b=4096\), \(g=0.5\), and \(\lambda=0.8\), the branch-resolved implementation was compared with the previously archived clipped implementation over the Chapter 2 spatial domain at selected reference times. The sampled occupations agree to numerical precision. The existing thesis figure exports are retained; the canonical implementation is clearer about the mathematical branch supports.

This note records the support correction, not the full Poisson-summation derivation. The detailed derivation can be added separately if it is intended for public release.
