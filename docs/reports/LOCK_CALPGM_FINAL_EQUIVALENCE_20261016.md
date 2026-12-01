# LOCK CALPGM final equivalence increment

Date: 2026-10-16

This increment contains no empirical or molecule-specific correction.  CH3O
is an external validation case; the implementation uses general CALPGM
operator conventions, Wigner recoupling, algebraic parameter constraints,
rank-aware nonlinear least squares and reusable compiled blocks.

## 1. Native fit of unresolved observations

LOCK assigns all 970 published CH3O components and collapses them into 629
measured features.  Two independent starts were fitted with analytic
Hellmann--Feynman derivatives:

| Start | Iterations | RMS / MHz | normalized RMS | reduced chi square |
|---|---:|---:|---:|---:|
| perturbed experimental constants | 4 | 0.09764910 | 0.96120064 | 0.97670134 |
| QM predicates | 4 | 0.09764961 | 0.96120065 | 0.97670136 |

SPFIT reports 0.097572 MHz.  The two LOCK solutions differ by only 0.0169
SPFIT standard deviations RMS.  Ratio-constrained constants are eliminated
algebraically and their derivatives are propagated by the chain rule.

The frequency-only Jacobian has rank 34 for 35 requested variables.  The
unobservable additive energy origin is detected from its derivative column,
frozen and reported with a null uncertainty.  The QM-predicate calculation
has augmented rank 35 and gives the origin a finite predicate-controlled
uncertainty.  No hidden regularizer is added.

Machine-readable result:
`docs/reports/lock_ch3o_native_fit_validation_20261016.json`.

## 2. Statistical diagnostics

The fit artifact records every observed-minus-calculated residual, chi square,
data and augmented ranks, singular values, covariance and correlation
matrices, per-parameter uncertainties and the five weakest singular-vector
combinations.  The native fitter accepts explicit stopping tolerances and
freezes only columns below a configurable relative derivative threshold.

## 3. SPCAT frequencies and intensities

The direct coupled-`F` dipole matrix uses CALPGM Wang phases and Wigner
recoupling.  With the published 2.12 D `a`-axis moment and the SPCAT partition
function, LOCK reproduces all 3,148 catalog lines. Above the printed `KMAX`
boundary, GETQQ is represented by a rectangular isometry from the complete
signed-K working basis to the smaller symmetry basis:

| Quantity | Result |
|---|---:|
| matched catalog lines | 3,148 / 3,148 |
| frequency RMS | 0.00002872 MHz |
| log10 intensity RMS | 0.00002875 |
| unmatched transitions | 0 |

Machine-readable result:
`docs/reports/lock_ch3o_spcat_intensity_validation_20261016.json`.

## 4. Equivalent-nucleus multiplicities

Equivalent spin sectors now carry an explicit
`nuclear_spin_multiplicity`.  A deterministic canonical basis is constructed
from the cyclic-symmetry projector when the same total spin and symmetry occur
more than once.  The six-spin-one-half regression verifies normalization,
orthogonality and rejection of an invalid multiplicity.  Optional group
metadata and the existing explicit coupling paths represent multiple
equivalent and inequivalent groups without assuming a CH3O coupling tree.
The finite-group layer now constructs the complete product-spin permutation
representation and an explicit orthonormal basis for every irrep. Separate
equivalent sets combine by Kronecker products; one-member sets encode
inequivalent nuclei. A two-H3 plus one-inequivalent-spin regression exhausts
all 32 product functions.

## 5. Performance and continuous integration

Compiled CALPGM blocks and Wigner data are reused throughout a fit.  Parallel
block execution defaults to one BLAS thread per worker to avoid
oversubscription. The high-F solver retains the matrix already needed for the
projected diagonal and passes its independent GETMASK sectors directly to the
partial eigensolver. This removes repeated dense GETQQ projections from every
Krylov product. On the measured macOS arm64 host, 64 roots require 1.16, 1.18,
0.55 and 0.012 s including compilation at `F=12,17,19,20`; maximum residuals
remain below `6.1e-7 MHz`, and cached spectra agree within `2.7e-7 MHz`.

Machine-readable result:
`docs/reports/lock_calpgm_scaling_benchmark_20261016.json`.

The LOCK workflow runs the intensity and scaling checks on both Linux and
macOS.  The full 970-component fit runs for scheduled and manually dispatched
qualification jobs, limiting routine CI cost while preserving both platform
gates.

## 6. Independent regimes and QM predicates

Published 35ClCN constants exercise two inequivalent quadrupolar nuclei;
reversing the coupling order changes energies by only `2.8e-9 MHz`. The two H3
sets of dimethyl ether exercise a complete 64-dimensional product-spin basis
in the C3 x C3 internal-rotor subgroup, with orthogonality error `1.1e-15`.
The existing CH3CO test remains the independent electron spin--torsion case.
A real B3LYP/aug-cc-pVTZ 2-methylfuran seed expands seven predicates over
rotational, torsional kinetic, rho and Fourier-surface paths; its deterministic
measured-line split contains 37 training and 16 validation observations.
