# Microscopic versus hydrodynamic entropy

This section compares the exact subsystem von Neumann entropy from the fermionic correlation matrix with the GHD Yang–Yang entropy integrated over the subsystem and reservoir.

The thesis figure previews are preserved in `figures/thesis/`. Available generated PDF plots and lightweight JPEG previews are in `figures/generated/`.

The consolidated script defaults to 1,024 momentum points and a spatial integration step of 2. These are numerical-resolution settings, not model parameters. Increase `MOMENTUM_POINTS` and reduce `SPATIAL_STEP` in `src/compare_microscopic_hydrodynamic_entropy.py` for a higher-resolution run.

Run from the Chapter 2 directory:

```bash
python src/compare_microscopic_hydrodynamic_entropy.py
```
