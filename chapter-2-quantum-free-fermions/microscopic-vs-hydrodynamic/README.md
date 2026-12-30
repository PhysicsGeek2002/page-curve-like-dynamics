# Microscopic versus hydrodynamic entropy

This section compares the exact subsystem von Neumann entropy from the fermionic correlation matrix with the GHD Yang–Yang entropy integrated over the subsystem and reservoir.

Thesis figures are preserved in `figures/thesis/`; regenerated PDF figures and JPEG previews are in `figures/generated/`.

The reproduction defaults to 1,024 momentum points and a spatial integration step of 2. This setting was compared against 4,096 momentum points and unit spatial spacing at \(t=160,500,1020\); the relative differences in subsystem and reservoir entropy were below 0.12% for all three defects.

Run from the Chapter 2 directory: `python src/compare_microscopic_hydrodynamic_entropy.py`.
