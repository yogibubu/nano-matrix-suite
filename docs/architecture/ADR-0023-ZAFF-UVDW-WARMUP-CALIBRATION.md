# ADR-0023: ZAFF UvdW warm-up calibration and production freeze

## Status

Accepted and implemented.

## Context

Finite nonperiodic simulations remove the molecular environment outside the
explicit spherical or ellipsoidal domain. CPCM restores its electrostatic
response but not the missing mean van der Waals action. The spherical
fast-CPCM protocol therefore uses a density-correcting `UvdW` potential near
the outer boundary. ZAFF requires the extension to a deformable triaxial
ellipsoid, analytic derivatives, restartable SENTINEL sampling and a strict
separation between adaptive warm-up and production Monte Carlo.

The polynomial compression used in the original spherical protocol is not the
preferred ZAFF representation. ZAFF already uses Morse and Gaussian functions,
which are localized, differentiable and better controlled outside the fitted
shell centers.

## Decision

### Homothetic shell coordinate

For cavity center `c`, affine map `T`, site position `R_i` and
volume-equivalent radius `R_V = det(T)^(1/3)`, ARCHITECT uses

`rho_i = |T^-1 (R_i-c)|`, `d_i = R_V (1-rho_i)`.

The exact volume of shell `[rho_k,rho_(k+1)]` is

`4*pi*det(T)*(rho_(k+1)^3-rho_k^3)/3`.

This definition is invariant to cavity orientation and remains valid for
anisotropic deformation and breathing.

### Morse--Gaussian production field

For each environment type, the radial field is a Morse baseline plus signed
Gaussian corrections in inward depth. A compact quintic C2 switch makes the
energy and its first two derivatives vanish at the inner edge of the boundary
layer. The frozen evaluator supplies analytic energy, gradient and
Hessian-vector products and vectorized population energies.

### Warm-up update

`VdwWarmupCalibrator.observe_block()` consumes accepted Cartesian geometries
from one SENTINEL warm-up block. Measured species densities update the shell
bias through a diminishing iterative-Boltzmann step,

`Delta U_k = eta_b k_B T log[(rho_k+rho_p)/(rho_target+rho_p)]`,

where `eta_b` decreases as `1/sqrt(block)` and `rho_p` is a declared
pseudocount. The innermost shell fixes the otherwise irrelevant additive
constant.

At each block, ARCHITECT fits a provisional field. Morse minimum and exponent,
Gaussian count and widths, and ridge strength are selected on held-out shells.
The Morse depth is constrained non-negative; Gaussian amplitudes remain
signed and are solved by bounded regularized least squares.

### Freeze contract

The calibrator checkpoint records geometry, configuration, shell biases,
densities, fit audits, history and frozen status. `freeze()` requires the
declared minimum number of blocks and is irreversible. A frozen checkpoint
cannot accept another block. Only a result marked `FROZEN_FOR_PRODUCTION` may
be attached through `attach_calibrated_vdw_confinement`.

The ZAFF runtime rejects:

- a serialized `UvdW` field without `FROZEN_AFTER_WARMUP`;
- a model carrying a calibration audit not marked
  `FROZEN_FOR_PRODUCTION`;
- different ellipsoids for CPCM and `UvdW`.

Thus adaptive density correction cannot silently enter production MC and
detailed balance is preserved.

## Consequences

- SENTINEL retains ownership of MC/GA proposals and warm-up duration.
- ARCHITECT owns density measurement, field fitting and the production freeze;
  ZAFF owns analytic production derivatives of the frozen field.
- The frozen field is usable by LINK, SENTINEL and every other ZAFF consumer.
- A SENTINEL GA may supply alternative candidate hyperparameters, but the
  deterministic held-out grid is the reproducible default.
- Calibration benchmarks must report shell-density recovery, held-out fit
  error, orientation invariance and production freeze enforcement.
