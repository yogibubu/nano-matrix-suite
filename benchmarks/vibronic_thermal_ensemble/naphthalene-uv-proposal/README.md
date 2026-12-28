# Matched naphthalene UV inputs

The initial Cartesian geometries are from the supporting information of
[Barbiero and Vaníček](https://arxiv.org/abs/2608.20075). Both optimizations
and analytical Hessians use their B3LYP/6-31+G(d,p) model, with the Tamm–Dancoff approximation (TDA)
for the optically bright state. The reference uses full TDDFT. The authors identify the target as
the first TDDFT singlet at their level, the B2u state in their axis convention.
The proposed excited-state optimization requests six singlets. Confirm the
symmetry, transition dipole and electronic character at the initial and
final geometries before accepting the field. Verify both structures are
stationary and the 48 vibrational modes on each surface have real frequencies.

Execution plan for Oracle is two jobs, one at a time, using 8 threads and
32 GB per job. The pair provides matched fields for an adiabatic harmonic
Franck–Condon comparison to the published harmonic UV reference. The
anharmonic VCI correlation check from the existing ground-state IR archive
is a separate test.

## Completed TDA calculation and UV comparison

Both optimizations and analytical Hessians finished normally on Oracle.
The TDA root is Gaussian B1u throughout the optimization. In Gaussian's
standard orientation the long molecular axis is Y and the bright dipole
is along the short Z axis, corresponding to B2u in the article's axes.
The TDA oscillator strength at its minimum is 0.1044. Each field has 48
positive frequencies. The lowest frequencies are 174.07 and 149.36 cm^-1
on S0 and the bright surface, respectively. The force-field archive
contains both formatted checkpoints and complete logs.

The normalized Cartesian adiabatic Franck–Condon profiles use a unit
transition dipole, the published 0.963 vibrational-spacing factor and
a Lorentzian half width of 50 cm^-1. One translation of +1872.85 cm^-1,
determined from the 0 K harmonic maximum, is applied at every temperature.
The unshifted TDA origin is 34060.93 cm^-1. The half-L1 distances to the
published full-TDDFT harmonic profiles are 13.88% and 12.90% at 0 and
573 K. The corresponding distances to the single-Hessian spectra range
from 15.2% to 16.5% across the five temperatures. The 1200-to-1600 fs
window change is below 0.006%. The comparison is between TDA and full
TDDFT electronic fields.

For replay, extract the force fields and use Naphthalene_aHA.dat and
Naphthalene_aSHA.dat from the [published Zenodo archive](https://doi.org/10.5281/zenodo.17779461).
Run compare_uv.py on Oracle with the path to the SATI native executable.
