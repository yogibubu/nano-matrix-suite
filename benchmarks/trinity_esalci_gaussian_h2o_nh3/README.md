# Gaussian H2O and NH3 controls

`water_compare.py` compares Gaussian `Freq=Anharm` with ESALC-C and ESALC-I
on the same B3LYP/6-31G(d), SuperFineGrid, optimized H2O reference. The
reference log and formatted checkpoint are in `h2o/reference/`. Electronic
displacements run only on Oracle; the script caches each Cartesian E/G/H and
analytic dipole Jacobian in `h2o/point_cache/`. It uses one-mode `+/-0.16`
displacements, a shared reference Hessian, and the same frozen reference
gradient in both charts. A cache replay makes no new Gaussian calls.

The three harmonic frequencies and intensities coincide. The largest
Gaussian/ESALC-C fundamental difference is 0.1321 cm^-1 and the largest IR
difference is 0.0110 km/mol. For ESALC-I they are 0.1042 cm^-1 and 0.0061
km/mol. The machine-readable results are in `h2o/comparison.json`.

`nh3_diagnostic.py` checks the same-level Gaussian NH3 calculation against
the saved C3v-projected ESALC-C result. All six harmonic frequencies match
within 5.17e-5 cm^-1. Gaussian flags five directional cubic/quartic constants,
reports unavailable symmetry operations for the non-Abelian group, and splits
the E-bending fundamental by 0.5151 cm^-1. Its anharmonic bands are therefore
excluded as independent validation. The result is in `nh3/diagnostic.json`.

Neither input uses `NoSymm`. The manuscript names the electronic program
simply Gaussian; exact executable provenance remains in the archived logs.
