# Gaussian force constants at a saddle reference

A saddle remains a valid geometric reference for a variational treatment. Its
printed reduced Gaussian force constants require a real-coordinate import.
The reduced FI column uses complex normalization for the unstable mode; copying
its printed signs into a real-coordinate tensor is incorrect. An overflowed FI
entry is an acquired derivative, not an omitted coefficient.

Use `matrix_gaussian.saddle_qff.read_gaussian_saddle_qff`. It checks the explicit
harmonic/anharmonic mode correspondence, signed harmonic frequencies, imaginary
flags, physical k/K columns and their printing intervals. Physical-column
recovery of an overflow requires an explicit reconstruction setting and a
nonempty intersecting signed interval. Preserve the resulting audit with the
force field. The stable-minimum reduced reader rejects saddles and numerical
overflow entries.

Declare the printed-threshold and semidiagonal quartic model explicitly.
Unacquired four-distinct quartics are not measured zeros. Recovering physical
normalization does not supply these missing observations. Subsequent nonlinear
coordinate transformations must preserve the declared source coverage and
apply the complete coordinate chain, including residual forces.

For the archived formamide-water Ib planar reference, physical-column recovery
retains the overflowed first-mode diagonal quartic as 1254677.73 cm^-1, within
the printed-column interval [1254677.46, 1254677.99] cm^-1. This large normal
coefficient participates in coordinate-chain cancellations; it must not be
deleted because it is large. The independently evaluated finite-geometry
potential/dipole audit checks the resulting coordinate pullback separately
from coupled-spectrum qualification.
