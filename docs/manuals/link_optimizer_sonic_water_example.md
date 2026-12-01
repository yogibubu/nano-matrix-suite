# LINK Optimizer SONIC Example: Water

This file collects a compact, copy-ready example of the LINK optimizer running
in a frozen SONIC coordinate basis.  It contains the molecular input, the
SMITH/SONIC coordinate definition, the LINK command and the resulting optimizer
summary.

## 1. Cartesian Input

`water.xyz`

```xyz
3
water distorted for LINK SONIC example
O  0.0000000000  0.0000000000  0.0000000000
H  0.0000000000  0.0000000000  1.0200000000
H  0.9600000000  0.0000000000 -0.2600000000
```

The MATRIX container was generated from this XYZ and validated before building
the frozen SONIC coordinate set:

```bash
matrix smith build water.xyzin --symmetrize
matrix smith report water.xyzin water.sonic.txt
```

## 2. SONIC Coordinate Definition

Relevant `#GIC` section from `water.xyzin`:

```text
#GIC
SCHEMA oracle.xyz.gic.v1
CONTRACT_SCHEMA_VERSION oracle.xyz.gic.v1
STATUS BUILT
DEPENDENCIES VALIDATION=matrix.xyz.validation.v1 TOPOLOGY=matrix.xyz.topology.v3 SYNTHONS=matrix.xyz.synthons.v3 SYMMETRY=oracle.xyz.symmetry.v1
SEMANTIC_GRAMMAR NONE
INDEXING ATOMS=ONE_BASED
BACKEND matrix-smith-gicforge.v1
POINT_GROUP Cs
SYMMETRY_GROUP Cs
TOTAL_SYMMETRIC_IRREP A'
TOTAL_SYMMETRIC_GIC_COUNT 3
TOTAL_SYMMETRIC_GICS ApStr001,ApStr002,ApBend001
SYMMETRIZE TRUE
SYMMETRY_MODE POINT_GROUP_PROJECTOR
TARGET_RANK 3
RANK 3
PRIMITIVE_COUNT 3
GIC_COUNT 3
[PRIMITIVES]
P001 NAME=P001 FAMILY=STRETCH CLASS=ORDINARY FUNCTION=R ATOMS=1,2 GAUSSIAN=R(1,2)
P002 NAME=P002 FAMILY=STRETCH CLASS=ORDINARY FUNCTION=R ATOMS=1,3 GAUSSIAN=R(1,3)
P003 NAME=P003 FAMILY=BEND CLASS=ORDINARY FUNCTION=A ATOMS=2,1,3 GAUSSIAN=A(2,1,3)
[FROZEN_GICS]
GIC001 NAME=ApStr001 FAMILY=STRETCH IRREP=A' COEFFS=P001:1.000000000000
GIC002 NAME=ApStr002 FAMILY=STRETCH IRREP=A' COEFFS=P002:1.000000000000
GIC003 NAME=ApBend001 FAMILY=BEND IRREP=A' COEFFS=P003:1.000000000000
[GAUSSIAN_GIC]
ApStr001 = R(1,2)
ApStr002 = R(1,3)
ApBend001 = A(2,1,3)
```

SMITH/SONIC report excerpt:

```text
Backend: matrix-smith-gicforge.v1
Point group: Cs
Symmetry group: Cs
Totally symmetric GICs: ApStr001, ApStr002, ApBend001
Target rank: 3
Final rank: 3
Frozen GIC count: 3
Selected Families
-----------------
BEND: 1 (ORDINARY)
STRETCH: 2 (ORDINARY)
```

## 3. LINK Optimizer Command

```bash
matrix link optimize water.xyzin \
  --run-dir link-sonic \
  --coordinate-kind sonic \
  --coordinate ApStr001 \
  --coordinate ApStr002 \
  --coordinate ApBend001 \
  --backend gaussian \
  --route "#p HF/STO-3G Force" \
  --max-steps 40 \
  --trust-radius 0.10 \
  --max-trust-radius 0.20 \
  --fd-step 0.01
```

The run used Gaussian HF/STO-3G gradients through the MATRIX QM adapter.  LINK
projected the Cartesian gradients onto the frozen SONIC basis and applied the
Gaussian-like combined convergence criteria for energy, maximum/RMS forces and
maximum/RMS displacements.

### Exact-Hessian minimum recovery

Minimum recovery is an explicit post-optimization policy. If the final exact
Cartesian Hessian has index greater than zero, LINK clusters unstable modes by
frequency. An isolated mode produces positive and negative displacements, but
a true two-dimensional unstable irrep is treated as one order-parameter
subspace rather than as two arbitrary eigensolver vectors. LINK restricts the
parent symmetry operations to that subspace, enumerates inequivalent
maximal-isotropy rays for finite groups, and uses one representative of the
continuous transverse orbit for a linear molecule. Opposite signs are merged
only when a parent operation exchanges them.

```bash
matrix link optimize molecule.xyzin \
  --run-dir link-minimum \
  --coordinate-kind sonic \
  --backend gaussian \
  --route "#p B3LYP/6-31G(d) Force" \
  --minimum-recovery \
  --allow-symmetry-lowering \
  --minimum-recovery-displacement 0.05 \
  --minimum-recovery-mode-degeneracy-tolerance 10.0
```

The recovery option implies an exact final Hessian. Each displaced geometry is
reperceived by ORACLE. LINK identifies the isotropy subgroup of the selected
mode: parent operations that leave the eigenvector unchanged are retained,
whereas operations that reverse it exchange the positive and negative
branches. ORACLE's subgroup assignment must match this mode analysis before
SMITH builds a complete all-irrep SYCART chart. This is the robust default near
a transition state or higher-order saddle, where an internal-coordinate chart
may be singular or topology-dependent. The parent exact Cartesian Hessian is
transported to each chart, while symmetry projection of the branch gradient is
released so that the subgroup labels the branch without truncating its
vibrational space. Each branch is then optimized by
LINK without sharing optimizer state with the other branch. A branch is
selectable only after its own exact Hessian certifies index zero; when both
branches qualify, the lower-energy result is selected. The complete decision
record is written to `link-minimum/minimum-recovery/minimum_recovery.json`.
No branch is launched when the source Hessian is already index zero or when no
exact final Hessian is available.

The TiO2 validation in
`benchmarks/link/tio2_degenerate_branching` starts from a linear `Dinfh`
index-two stationary point with a degenerate unstable bending pair. The
continuous axial orbit and the two signs reduce to one representative. Its
`C2v` SYCART branch converges in 13 macrosteps to a bent, exact-Hessian index-zero
minimum.

### Symmetry-lowered transition-state branching

An explicitly requested TS search can continue automatically when its exact
full-space Hessian has index two, provided that the two imaginary modes have
distinct roles: one mode must be totally symmetric in the frozen parent group
and the other must lower that symmetry. For example:

```bash
matrix link optimize transition-state.xyzin \
  --run-dir link-ts \
  --coordinate-kind sonic \
  --backend gaussian \
  --route "#p PBE0/def2SVP Force" \
  --stationary-point transition-state \
  --transition-state-branching \
  --allow-symmetry-lowering \
  --ts-branch-displacement 0.05
```

LINK generates independent positive and negative seeds along the transverse
imaginary mode. The parent reaction kernel and exact index-two Hessian are
retained, while the reaction-mode eigenvector is supplied explicitly to the
branch optimizer for Cartesian overlap tracking. The retained point group is
the mode's isotropy subgroup, verified independently against ORACLE before
SMITH constructs a frozen SYCART basis for that subgroup. LINK activates the
complete non-redundant vibrational basis, including every irrep: the reaction
mode and the transverse symmetry-breaking mode must both remain in the TS
search space. The subgroup classifies and audits the branch; it does not
truncate the vibrational space. No backend-specific GIC functions are needed,
and every QM backend receives ordinary Cartesian geometries and derivatives.
This non-redundant chart is preferred to redundant internal coordinates for TS
branching because it remains well-defined when the displaced geometry makes
the local bonding topology ambiguous or an internal-coordinate primitive
singular. A later handoff to SONIC is possible once a basin and its topology
are stable, when the curvilinear chart can reduce the remaining iteration
count.
A branch is certified only
when its fresh Cartesian Hessian has index one and its final negative mode
overlaps the parent reaction mode above the configured transition-mode
threshold. The audit is written to
`link-ts/transition-state-branching/transition_state_branching.json`.

The quasi-Newton model can be initialized from an explicitly declared physical
Hessian instead of the default Fischer--Almloef chemical seed. For a multilevel sequence, a cheap low-level
frequency calculation can seed the first higher-level optimization:

```bash
matrix link optimize water.xyzin \
  --run-dir link-sonic-b3lyp \
  --coordinate-kind sonic \
  --coordinate ApStr001 \
  --coordinate ApStr002 \
  --coordinate ApBend001 \
  --backend gaussian \
  --route "#p B3LYP/6-31G(d) Force" \
  --initial-hessian-seed-backend gaussian \
  --initial-hessian-seed-route "#p HF/STO-3G Freq"
```

The seed job is written under `link-sonic-b3lyp/hessian_seed` by default.  MATRIX
reads the Cartesian Hessian through the same multi-engine Hessian adapters used
by GF (`gaussian`, `orca`, `molpro`, `mrcc`, `cfour`, or a frozen `xyzin`
section) and projects it into the active optimizer coordinates.  Existing
Hessians can be supplied directly, for example with
`--initial-hessian-engine orca --initial-hessian-file job.out`.  If the
frequency job requires a site-specific input, `--initial-hessian-seed-command`
can generate the file first and the same `engine/file` reader is then used.
Each optimization also writes `optimizer_hessian.json`, the final BFGS Hessian
in the same coordinate basis; this file can be passed to a later run with
`--initial-hessian`.

If the imported geometry is not stationary, supply the matching Cartesian
gradient (hartree/bohr) to activate ARCHITECT's sparse analytic B-prime
correction:

```bash
matrix link optimize water.xyzin \
  --run-dir link-sonic-imported-curvature \
  --coordinate-kind sonic \
  --backend et --gradient-mode analytic \
  --initial-hessian-engine orca \
  --initial-hessian-file previous.out \
  --initial-hessian-gradient-file previous-gradient.json \
  --initial-hessian-b-prime-workers 8
```

The gradient file may be JSON (key
`cartesian_gradient_hartree_per_bohr`), NumPy `.npy`, or a plain text vector.
The summary source is suffixed with `architect-b-prime`, so a corrected import
cannot be confused with a stationary-point or linearized projection.

For a Cartesian import the backend geometry and Hessian are first brought into
the frozen molecular frame. The ordinary Jacobian projection is exact at a
stationary point. Away from stationarity LINK records it explicitly as a
linearized initial Hessian; the full curvilinear correction requires the
sparse B-prime service owned by ARCHITECT. A labelled SONIC restart Hessian
does not require this Cartesian transformation and is accepted only for the
same ordered active-coordinate contract.

In a multilevel optimization sequence the recommended policy is explicit:
use a cheap frequency calculation only for the first physical Hessian seed,
then pass the final `optimizer_hessian.json` from one level as the
`--initial-hessian` of the next level.  The file is written in the active
optimizer coordinate basis, so it must be reused with the same frozen Cartesian
or SONIC coordinate model.

The same Cartesian Hessian adapters are available to the GF/SONIC workflow:

```bash
matrix gf \
  --xyzin water.xyzin \
  --hessian-engine orca \
  --hessian-file orca.out \
  --write-hessian-section \
  --symmetry-blocks
```

This reads the external Cartesian Hessian through the engine-specific adapter,
then normalizes it with the single `matrix_qm.HessianInput` contract shared by
GF and the optimizer.  Dimensions, units, finiteness, symmetry and provenance
are therefore checked before either consumer sees the matrix.  GF builds the
B/G matrices from the frozen SONIC definition in `water.xyzin` and optionally
stores `#CARTESIAN_HESSIAN` so later runs can use the `xyzin` file alone.

The native xTB bundle can be consumed without an intermediate conversion. The
explicit companion paths make atom ordering and the source-frequency comparison
fully reproducible; when omitted, MATRIX uses the standard sibling files
`xtbopt.xyz` and `vibspectrum`:

```bash
matrix gf \
  --xyzin water.xyzin \
  --hessian-engine xtb \
  --hessian-file xtb-run/hessian \
  --hessian-xtb-geometry xtb-run/xtbopt.xyz \
  --hessian-xtb-spectrum xtb-run/vibspectrum \
  --write-hessian-section
```

For production workflows the two stages can be chained directly:

```bash
matrix link optimize-gf water.xyzin \
  --run-dir link-opt-gf \
  --coordinate-kind sonic \
  --coordinate ApStr001 \
  --coordinate ApStr002 \
  --coordinate ApBend001 \
  --backend gaussian \
  --route "#p B3LYP/6-31G(d) Force" \
  --initial-hessian-seed-backend gaussian \
  --initial-hessian-seed-route "#p HF/STO-3G Freq" \
  --gf-hessian-engine orca \
  --gf-hessian-file orca.out \
  --gf-write-hessian-section \
  --gf-symmetry-blocks
```

The command writes the optimized geometry to `link-opt-gf/optimized.xyzin`,
stores the optimizer's final coordinate-space Hessian, and then runs GF using
the supplied Cartesian Hessian source and the optimized `xyzin`.  It also
writes `optimize_gf_workflow.json`, which records the optimizer summary, final
coordinate-space Hessian, optimized geometry, external Hessian source and the
geometry check.  The contract is explicit: the external Cartesian Hessian is
the source of F, while B and G are built from the optimized `xyzin` geometry.

The optimizer stores an unconditioned physical/secant Hessian and uses a
separate full-Wilson-metric model for the safeguarded RS-RFO step. Minima use
Powell-damped BFGS and transition states use canonical MSP/Bofill. Spectral
conditioning is applied only to the step model, never after the secant update.
Rejected steps contract the single Cartesian trust region; there is no
backtracking line search. A required reset rebuilds the declared chemical seed
at the current geometry and never substitutes a metric diagonal. The trace
records the step policy, Hessian spectrum diagnostics, rejected trials, update
status, geometry short-contact checks and frozen-SONIC drift warnings so failed
optimizations are diagnosable rather than silent.

The selective finite-difference policy is conservative by construction.  If an
electronic-structure adapter returns analytic Cartesian gradients, LINK always
projects the full gradient into the active Cartesian or SONIC coordinate space.
If only energies are available, finite differences are taken directly along
the active optimizer coordinates; selective refreshes can skip only coordinates
that are simultaneously force-inactive, locally stable in the surrogate model
and weakly coupled in the current Hessian.  A configurable minimum refreshed
fraction prevents the optimizer from becoming underdetermined when the
surrogate is still young.  If a selective step is rejected or the refreshed
gradient grows beyond the configured factor, the optimizer falls back to full
coordinate finite differences for the rest of the run; the trace records this
as `selective_fallback_status=fallback_full_fd`.

The compact validation benchmark can be run without external quantum-chemistry
programs:

```bash
matrix link benchmark-optimizer --run-dir link-optimizer-benchmark
```

It runs small H2O, NH3 and H2CO quadratic reference optimizations with both
full and selective energy finite differences, then writes
`optimizer_validation_benchmark.json` and `.md`.  The benchmark is a smoke
validation of optimizer control logic; production accuracy is determined by
the selected electronic-structure backend and coordinate model.

On each configured remote host the same validation ladder should be run with
the production electronic-structure adapters before a large campaign. Engine
executables and SSH aliases are selected through `matrix-set`; no host-specific
installation path is part of the MATRIX contract. A minimal adapter check is:

```bash
matrix qm remote-status --machine ORACLE
matrix link optimize h2o.xyzin --run-dir oracle-link-h2o \
  --coordinate-kind cartesian --backend orca --route "HF STO-3G EnGrad" \
  --initial-hessian-seed-backend orca --initial-hessian-seed-route "HF STO-3G Freq"
```

Repeat the same H2O/H2CO smoke with `gaussian`, `molpro`, `mrcc` and `cfour`
before using those engines in production.  For CFOUR prefer the precompiled
`xcfour` path and keep `GENBAS` reachable through `MATRIX_CFOUR_HOME`.

The older Gaussian-specific Hessian seed switches are kept as deprecated
compatibility aliases.  New workflows should use the multi-backend
`--initial-hessian-engine/--initial-hessian-file` and
`--initial-hessian-seed-backend/--initial-hessian-seed-route` interface.
For CFOUR Hessian files the companion `GRD` and output files can be supplied
with `--initial-hessian-cfour-grd/--initial-hessian-cfour-output` or
`--gf-hessian-cfour-grd/--gf-hessian-cfour-output`.

## 4. Optimizer Output

Console output:

```text
status: converged_gaussian
converged: 1
final_energy_hartree: -74.9659011925
qm_evaluations: 7
cache_hits: 0
cache: link-sonic/optimizer_cache.jsonl
trajectory: link-sonic/optimizer_trajectory.xyz
trace: link-sonic/optimizer_trace.jsonl
summary: link-sonic/optimizer_summary.json
final_hessian: link-sonic/optimizer_hessian.json
```

Summary values:

```json
{
  "status": "converged_gaussian",
  "converged": true,
  "final_energy_hartree": -74.9659011925,
  "final_q": [
    -0.031840426312955916,
    -0.005930732270645379,
    -0.08736484506297862
  ],
  "final_convergence": {
    "energy": true,
    "max_displacement": true,
    "max_force": true,
    "rms_displacement": true,
    "rms_force": true
  },
  "final_gradient_inf_norm": 0.00011859586074445752,
  "final_gradient_rms_norm": 0.00008408659827713096,
  "final_displacement_inf_norm": 0.0004220080592950432,
  "final_displacement_rms_norm": 0.00024427175192820043,
  "qm_evaluations": 7,
  "cache_hits": 0
}
```

Final Cartesian geometry:

```xyz
3
LINK SONIC optimized water, HF/STO-3G
O -0.0178476733 -0.0000000000 -0.0024694766
H  0.0312098433  0.0000000000  0.9856900971
H  0.9466378300  0.0000000000 -0.2232206205
```
