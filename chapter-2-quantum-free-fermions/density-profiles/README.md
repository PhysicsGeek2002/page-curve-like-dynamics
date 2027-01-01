# Density profiles

This section compares the exact microscopic density profiles from the free-fermion correlation matrix with the Euler-scale GHD prediction for the conformal, hopping, and density defects.

The thesis PDFs and their PNG previews are retained in `figures/thesis/`. The available generated outputs are in `figures/generated/`. These are two-panel plots: exact microscopic density on the left and the hydrodynamic prediction on the right.

The microscopic curves retain coherent oscillatory structures; these are absent from GHD because the hydrodynamic description is coarse-grained at the Euler scale. The broad density fronts and their propagation are reproduced well.

Run from the Chapter 2 directory:

```bash
python src/plot_density_profiles.py
```

The default times are \(t=40,80,120,160,200,300\), with the reference system size and defect strength from the thesis.
