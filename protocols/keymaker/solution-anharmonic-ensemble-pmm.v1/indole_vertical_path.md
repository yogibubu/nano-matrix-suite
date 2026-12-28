# Shared ground-state path for vertical indole vibronic models

The imaginary mode of planar Lb identifies the out-of-plane coordinate. Its
mass-normalized direction is transported to the H20 S0 reference and projected
onto the S0 vibrational space. It does not define an excited-state relaxation
path for the vertical models.

At each of the thirteen approved amplitudes, LINK's existing constrained Qim
optimizer relaxes the transverse coordinates on S0 using native GDV gradients.
Lb and La are then evaluated at the identical S0-relaxed geometry. Thus the
thirty-nine state energies refer to thirteen geometries, rather than to three
separately relaxed paths. No excited-state geometry optimization is part of
this acquisition. The established adiabatic-Hessian Lb reference remains a
separate comparison.

The frozen request records the amplitudes, electronic settings and finite
budgets. The per-point electronic-call counter is persisted before evaluation;
restarts preserve it and the GDV checkpoints. A failed gate does not authorize
new points or larger budgets.

The KeyMaker owner `matrix_dvr.analytic_surface` fits the signed coordinate with
`even_chebyshev` degree six or eight. Its domain is symmetric about zero, its
terms contain only even powers, and the held-out amplitudes remain excluded
from the qualification fit. All dense DVR values come from the validated
analytic function under `dvr-sparse-analytic-fit.v1`.

The harmonic comparison retains a stable ground-state-curvature control. An
imaginary frequency is never converted into a positive oscillator frequency
by taking its absolute value. The completed harmonic controls retain both
ground- and excited-state residual forces at their declared references.
