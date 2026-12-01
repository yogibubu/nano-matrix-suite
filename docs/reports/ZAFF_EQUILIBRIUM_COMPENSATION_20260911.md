# Preserving existing ZAFF equilibria with full electrostatics

Latest protocol update: use PCS2, not SE, for the reference library. The
following SE-water sections are historical controls. Reference molecules are
parameterized using their QM Hessians and fixed CM5/Mayer/nonbonded data;
new molecules receive parameters by synthon interpolation without fresh QM
calculations or molecule-specific refits. See `ZAFF_WATER_L1_PCS2_20260911.md`
for the first L1 qualification on MAC-STUDIO and its failed stationarity gate.

## Water correction: semiexperimental angular target

The subsequent user instruction supersedes the old water-angle target below:
**water must reproduce the LCB25-SE angle, 104.534892735 degrees**, not
108.888103417 degrees. The old O-H equilibrium targets and original diagonal
curvatures remain unchanged. The previous experiment is retained as a control,
not as the currently accepted water parameterization.

The driver now accepts `--preserve-equilibria --semiexperimental-angle
--semiexperimental-root lcb25-se`. The SE geometry is resolved through the
existing managed LCB25 interface; only its angle is used in calibration.
The source water XYZ SHA256 is
`31530d422d24de14cac8364db283bf7a69d5f8780e61290640dbe60afc5fb6d6`.
Digits reported here describe the supplied XYZ, not an experimental uncertainty.

The target curvatures are evaluated at the *original* donor equilibrium and
retained numerically; explicit-field derivatives are instead evaluated at the
new target geometry. Thus changing the angle does not inadvertently replace
the curvature target by the old potential's off-equilibrium curvature.
ARCHITECT refits the effective parameters to cancel the complete analytic
gradient at the new geometry, retaining full Gaussian and relaxed QEq/SQE
electrostatics, including 1-2/1-3, and the original nonbonded/switch terms.

On ORACLE with one thread, all three starts converge in **6 / 8 / 7** iterations.
The maximum angular target error is 2.78e-9 radian (1.60e-7 degree); the maximum
O-H target error is 3.35e-9 angstrom. The relative diagonal-curvature error at the
target is below 1.05e-15, and the local full Hessian is positive definite.
Serialized native E/G parity and SONIC Hv validation also pass.
Sixteen selected refit/construction tests pass, including an explicit regression
that the SE angular override does not change O-H targets or mutate the donor.

New raw result: `benchmarks/zaff/water_refit_20260911/oracle-se-angle.json`;
remote result: `/example/compute-workspace/fast_scratch/zaff-refit.0mBX3x/results-se-angle.json`.
The angle comparison against LCB25 is now a calibration check, not independent
validation. No global library or production checkout has been overwritten.

## Approved starting point

The initial target is the existing stretching/bending equilibrium parameters,
not LCB25-SE geometries. ARCHITECT refits the current functional forms so that
the complete field, including electrostatic 1-2 and 1-3 interactions, retains
these equilibria. Existing diagonal curvatures are retained as the initial
curvature target. No new QM calculation or global parameter-library overwrite
is involved. Subsequent LCB25 geometry/force-field records will improve these
targets, with synthon interpolation supplying new molecular environments.

For missing ZAFF coverage, the intended donor is GFN-FF. A *total* GFN-FF
reference already includes its own electrostatics: its equilibrium and total
curvature define the target, from which the explicit target-ZAFF contribution
is subtracted once. Adding both complete electrostatic models, or subtracting
GFN-FF electrostatics again from an already total-curvature target, is wrong.
This bookkeeping has a synthetic unit test; a chemically uncovered GFN-FF donor
case has not yet been molecularly qualified by this change.

## Implemented construction boundary

`matrix_architect.equilibrium_refit.refit_valence_equilibria` accepts a declared
local coordinate vector, target diagonal curvatures, and analytic gradient and
diagonal-Hessian contributions of all terms kept explicit. It returns new
Morse/Exp-PE stretch and nonlinear BO-damped bend potentials, plus a versioned
audit. Inputs are not changed.

`matrix_architect.force_field_pipeline.prepare_equilibrium_refitted_terms`
connects this operation to the existing SONIC term specifications. It preserves
family names, coordinate labels and donor provenance. The resulting parameters
are passed to the existing family factories and runtime kernels. Refitting is
performed once at construction, not inside E/G/Hv evaluation. This is an explicit
construction API, not a silently enabled global replacement of every seed.

At the target geometry, the equations are

```
g_bonded + g_explicit = 0
diag(H_bonded) + diag(H_explicit) = target_diagonal
```

For a nonlinear bend `V = A s1(r1) s2(r2) (cos(theta)-cos(theta0))^2`,
the angular slope and curvature determine `A` and `theta0` analytically.
The resulting radial derivatives of its BO switches then enter the stretching
compensation. Thus fitting bend and stretch families separately does not discard
the radial contributions of the bend potential.

Each stretch keeps its well depth and its functional family. Its range and center
solve two scalar derivative equations. Numerical parameter Jacobians in this
small solve do not construct molecular Hessians from gradient differences;
molecular derivatives used by the fitter are analytic. Bend switch parameters,
charges, charge response and nonbonded parameters remain unchanged.

The fitter stores vectors and local three-coordinate derivative blocks, not a
dense molecular matrix. This observation alone is not an end-to-end scaling
claim: supplying the target derivatives has its own cost. Positive diagonal
curvatures do not certify a coupled minimum; the water qualification additionally
checks the complete local 3x3 Hessian. Full coupled/anharmonic fitting remains
the separate existing ARCHITECT zoomable path.

Linear bends, missing coordinate coverage, nonphysical solutions and failed
derivative gates are rejected explicitly. For a general redundant primitive
chart, compatible target geometry and chart/gauge-consistent derivatives must
be supplied; independently imposing mutually incompatible bond/angle reference
values is not permitted by the caller contract.

## Water qualification on ORACLE

Run on `oracle.example.invalid`, one BLAS/OpenMP thread, in the isolated directory
`/example/compute-workspace/fast_scratch/zaff-refit.0mBX3x`, without changing the production checkout.
The input is `benchmarks/zaff/adaptive_water_20260911/input.json`, SHA256
`70d4f119457364bf8204a733f69c74f8dcf3d76b66eb7a19636dbc3d966867fa`.

The existing water seed uses MM3 Morse stretches and GAFF curvature with an
ORACLE angular reference. These exact starting forms are retained. Gaussian
electrostatics plus relaxed QEq/SQE response are fully active; there are no
electrostatic 1-2/1-3 exclusions. The original nonbonded Exp-PE also remains active.

| Model / target | Mean O-H / angstrom | H-O-H / degree | Iterations, three starts |
| --- | ---: | ---: | --- |
| Existing parameter equilibria (target) | 0.964310003 | 108.8881034 | — |
| Original field without electrostatics, with nonbonded Exp-PE | 0.962855595 | 108.9080919 | 6 / 8 / 8 |
| Original field with full electrostatics | 0.937372383 | 114.8629536 | 7 / 8 / 7 |
| Compensated field with full electrostatics | 0.964310003 | 108.8881034 | 6 / 9 / 7 |

The target is the old *parameter* equilibrium, not the slightly shifted minimum
of the old bonded-plus-nonbonded field. The two original O-H values differ by
about 2.3e-6 angstrom; both individual targets are preserved rather than silently
averaged or retyped.

All nine runs use the same analytic-gradient BFGS/SONIC protocol and stopping
threshold (`gtol=1e-8`). Across the three compensated optimizations, the maximum
O-H target error is 1.16e-9 angstrom and the maximum angular error is
1.82e-9 radian. At the exact target, the maximum absolute internal gradient is
1.46e-16 and the maximum relative diagonal-curvature error is 3.93e-16.
The complete local Hessian is positive definite.

The JSON contains the compensated seed model, not only fitted scalar numbers.
Reloading this artifact in `ZaffSeedDynamicsRuntime` reproduces energies and
gradients at the target and two displaced points: maximum energy mismatch
1.12e-16 hartree (after the documented constant Morse offset), internal-gradient
mismatch 1.81e-16. SONIC analytic Hv versus gradient finite differences is below
3e-11 at the diagnostic probes. Finite differences are validation only.

The existing MM3 well depths remain unchanged. Effective radial centers become
approximately 0.9918671 and 0.9919994 angstrom; these are compensated potential
parameters, **not** the molecular equilibrium lengths. The original radial
switch reference distances remain unchanged.

## Reproduction and remaining work

```
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python tools/benchmarks/refit_water_electrostatics.py \
  --input benchmarks/zaff/adaptive_water_20260911/input.json \
  --output results-preserved-equilibria-pipeline.json --preserve-equilibria
```

Archived local result:
`benchmarks/zaff/water_refit_20260911/oracle-preserved-equilibria.json`, SHA256
`4a7b07d09ebc68df856f8a810ed39ad8c65ac97391ed5c8451c42acc455df239`.
The result records source hashes, thread counts, complete parameters and all runs.
The benchmark directory follows the existing ignored-raw-results convention.
Earlier scan-fit results are retained separately and are not relabelled as this
equilibrium-constrained experiment.

Verification: 36 selected local tests pass (including the new construction bridge,
electrostatic exclusions and SONIC kernels); the six new equilibrium-refit tests
also pass on ORACLE. Ruff passes for all four touched Python files.

Still required before universal activation: a reference-molecule series,
qualified GFN-FF-derived missing-coverage cases, and integration of enriched
LCB25 force-field records into the existing synthon-donor resolver. This change
neither creates such records nor claims they already exist. Under the updated
user protocol, compensation is performed for reference molecules; new molecules
receive parameters by synthon interpolation, without a new QM calculation or
target-molecule refit. Transferability must be established on held-out molecules.
