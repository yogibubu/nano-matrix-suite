# Ia: finite constrained-minimum acquisition

## Authorization and budget

On 26 October 2026 the user authorized the work required to finish the Ia fit
and explicitly allowed additional electronic points. The frozen extension
contains **16 points: 14 training and 2 held out**. It does not replace or
reassign the two holdouts of the previous frozen-geometry acquisition.

The protocol remains `dvr-sparse-analytic-fit.v1`: a finite electronic
acquisition followed by an analytic fit, independent validation and grids
generated only by evaluating the analytic function. No automatic additional
electronic points or QM grid refinement are permitted by this plan.

## Why these sources

Earlier models inferred large transverse relaxations from quadratic expansions
at frozen geometries. Their predictions did not reproduce the independently
relaxed one-LAM path consistently. The extension instead measures minima
subject to the four physical angular constraints, with a full Cartesian
gradient, Hessian, dipole and dipole derivatives at each optimized geometry.
This is intended to remove reliance on a large quadratic extrapolation of
the transverse stationary point. It is not a claim of final model validation.

The three intrinsic torsions use displacements of plus/minus 18 degrees at
water torsions of 45 and 80 degrees (12 training points). Two further training
points keep all three intrinsic displacements zero at water torsions of 80
and 105 degrees. The held-out mixed displacements in degrees are
(12, -10, 14, 60) and (-14, -12, 10, 95).

The four one-based Gaussian dihedrals are D(2,1,3,5), D(2,1,3,6),
D(3,2,1,4), D(1,2,8,9). Their native angular origins are respectively
(180, 0, 0, 0) degrees. Only these four torsions are frozen. All other
geometry parameters are optimized. Starting structures retain the already
measured nearby one-LAM geometry before changing the four declared angles.

## Electronic and derivative handling

The electronic level is revDSDPBEP86-D3/jun-cc-pVTZ, 5D/7F,
SCF=(Conver=10), SuperFineGrid, constrained Opt/ModRedundant followed by
Freq/NoRaman. The source writer validates the Gaussian route policy.
The basis hash is
`bd3b3075a24a2b36b247f00cd3280f71dd2866c9a0872ea29b8ddcc6adfd9dd7`.
Each job uses 12 cores and 24 GB; at most four jobs run concurrently.

The gradient is retained because a constrained minimum is not an
unconstrained stationary point. Its internal Hessian must contain both
J-transpose H J and the gradient times coordinate-curvature term. The
transport driver archives the complete internal first/second jet before
deriving Schur curvature or response diagnostics. It reports residual
transverse gradients and an estimated local Newton displacement separately;
it does not silently replace a calculated geometry by that estimate.
The full parent F3/F4 archive is retained unchanged. This acquisition does
not change the algebraic isotope transformation or any observable omission.

## Hosts and recovery

The verified electronic host is `oracle.sns.it`. Its campaign directory is
`/local/scratch/home/enzo/JPCL_interMol/Ia_relaxed_source_20261026`.
Geometry preparation ran on verified Mac Studio. The laptop performs
file transfers and checksum checks only.

`matrix_gaussian.finite_acquisition` executes the frozen plan and reuses
completed, hash-verified sources. Incomplete jobs and checkpoints are retained;
they are never implicitly restarted. The source basis, plan, runtime and
writer are hashed. A separate file-transfer process copies each completed
point, including checkpoint, to the laptop and verifies its stored hashes.
Both input and final torsion identity are checked.

The frozen plan SHA256 is
`5062292f80b98fe26e0fa86abb5a559cb893bca5e69ab70f58c48a0b81f8d6d8`.
Local artifacts and backup status are under
`morpheus_fam/complex/coupled_H_oop_DVR_20261025/relaxed_acquisition_20261026`.

## Status at launch

All 16 input geometries passed transport preflight. Four electronic jobs
were started on Oracle. No SE result is derived from this extension yet.
The subsequent fit must keep the planar equilibrium reference, the existing
PCS4/NERD physical predicates, the agreed geometric bounds and parent priority.
