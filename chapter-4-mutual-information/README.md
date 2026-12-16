# Chapter 4 — Mutual Information in Classical Systems

This chapter studies classical correlations between a finite system and a reservoir using mutual information. It considers independent Brownian particles across a semi-permeable interface, non-interacting ballistic particles, and finite hard rods.

## Subfolders

- `brownian-diffusion/` — partially transmitting/absorbing boundary calculations, including infinite- and finite-reservoir schemes.
- `ballistic-particles/` — independent ballistic particles with a Maxwell–Boltzmann velocity distribution.
- `finite-hard-rods/` — exact enumeration of the particle-number distribution and its Shannon entropy contribution for small particle numbers.

**Important interpretation:** for finite hard rods, the computed quantity is the particle-number term `H(N_A)`. The thesis derives that this is a lower bound on the full mutual information; it is not the complete mutual information because the conditional mutual-information term was not evaluated. Preserve this qualification in plots, captions, and documentation.
