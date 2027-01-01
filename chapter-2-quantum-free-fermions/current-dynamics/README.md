# Supplementary current dynamics

This section preserves the conformal-defect GHD current plot supplied alongside the Chapter 2 figure materials. The current is evaluated directly as the quasiparticle flux through the junction,

\[
I(t)=\int_{-\pi}^{\pi}\frac{dk}{2\pi}\,v_k n_t(0,k),
\qquad v_k=2g\sin k.
\]

The vertical dotted lines indicate the subsystem-dependent ballistic time scale used in the comparison; dashed curves are \(t^{-2}\) reference guides. The supplied source PDF and PNG preview are in `figures/thesis/`, and an available generated PDF figure and JPEG preview are in `figures/generated/`.

Run from the Chapter 2 directory:

```bash
python src/plot_conformal_hydrodynamic_current.py
```
