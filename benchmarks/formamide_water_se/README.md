# Ia coupled intrinsic/intermolecular out-of-plane campaign

## Ib and Ic extension (27 October 2026)

The user requested the analogous coupled-LAM/SE treatment for both additional
observed monohydrates. `audit_complex_lam_sources.py` inventories the recovered
revDSD E/G/H, local-well VPT2, eight existing water-path points per isomer, and
dipole derivatives. Its four primitive gradients are a local tangent diagnostic,
not a replacement for the native ORACLE/SMITH production coordinate chart.

Both four-coordinate subspaces have rank four and a positive 17-coordinate
complement at the archived references. The planar Ib reference has one unstable
mode with 94.7% squared projection onto the active space; its branch-followed
minimum is also preserved.
Ic retains its native Cs geometry with noncoplanar, reflection-related water
hydrogens. A globally planar water geometry must not be imposed on Ic.

The existing water-only curves do not determine a coupled four-dimensional PES
or its transverse response. No production four-LAM DeltaVib or final Ib/Ic SE
geometry is implied by this inventory. Complete the separately budgeted sparse
analytic acquisition through `dvr-sparse-analytic-fit.v1`, qualify the potential
and transverse response, and use matched VPT2 observable counterterms before
the native bounded SE refinement. Preserve the full parent force field and
dipole derivatives. Reuse the existing electronic calculations and checkpoints.

Compare PCS4 and NERD references with the requested 3 mAngstrom / 0.5 degree
predicate limits. Treat the experimental tunnelling components with the shared
constraints of their spectroscopic Hamiltonians: they are not independent
isotopologues. In particular, Ic's fixed theoretical A is not an independent
experimental structural datum. Report dependence on predicates and reference
explicitly because only parent B/C information is available.

The necessary calculations were authorized subsequently on 27 October 2026,
with Mac Studio explicitly selected. `prepare_hydrate_lam_acquisition.py`
freezes a request-specified native integration tree and all sample geometries;
`run_acquisition.py` verifies the host and plan hash before launching GDV.
The frozen campaign uses twelve E/G/H/dipole-derivative points per isomer
(ten training, two held out), one eight-core worker for each isomer. The
simultaneous intrinsic angles reach 50 degrees and the water angle 135 degrees;
these sample locations do not define a qualified DVR domain. Broad-domain and
tail checks of the analytic fit remain necessary. For Ib a separate full parent
anharmonic calculation at the preserved planar geometry is needed: its archived
local-well field is at the branch-followed nonplanar minimum. Ic reuses its
existing parent field. No isotope electronic jobs are launched.

`backup_progress.py` accepts explicit remote/destination paths and multiple
completion records, so file copies continue until both acquisitions and the
parent anharmonic job terminate. Running binary checkpoints and scratch are
preserved on the compute host; inputs, logs, formatted checkpoints and exported
payloads are copied incrementally to the laptop.

The 24 sparse points completed without electronic failures. Their full 21-
coordinate E/G/H and dipole jets are transported by
`transport_hydrate_lam_sources.py`. The initial frozen-transverse scalar fits
do not pass the two reserved energy points; some displaced transverse Hessians
are indefinite. These are source/model diagnostics, not accepted DVR surfaces
or SE results. No additional electronic sampling follows automatically.

The general periodic-Hermite owner now accepts an explicit
`global_reflection_even=false` request for physical charts whose reflection is
not simultaneous reversal of every active angle. It then admits anchored odd
features, while preserving the exact reference Hessian and individual 2pi
periods. The default even-reflection contract and old serialized models retain
their previous behavior. This option does not replace the molecular reflection
or water-H exchange operator in a rovibrational calculation.

Tunnelling targets must include the rotational doublets themselves. Blanco
et al. label Ib substates arbitrarily 0/1 (splittings below about 25 kHz) and
Ic substates A/B (approximately 3--8 MHz, 3:1 spin statistical intensities).
Ic has an observed difference of 1.5319 MHz in B+C; the reported 2.13 cm-1
zero-J vibrational gap is a model estimate. Establish the permutation/parity
assignment before mapping these labels onto +/- eigenstates. Compare
state-specific rotational transitions, rather than identifying a microwave
doublet separation with the zero-J tunnelling gap. The experimental SI supplies
66 Ib and 26 Ic hyperfine transition frequencies; repeated identical entries
for unresolved components are blends, not measured zero splittings.

`run_saved_water_path_lock.py` provides a separate one-path exchange diagnostic
using the archived analytic Fourier potential and molecular geometries. Native
LOCK retains the rotation--torsion metric, the measure completion, and the two
water-H exchange sectors. After independently checking the geometry exchange,
roundoff in the kinetic fields is projected onto that exact symmetry before
volume differentiation. This is not a replacement for the full coupled PES.
On the archived Ic revDSD path it predicts only 0.064--0.142 MHz doublets for
J=2--5. The 128/32 to 256/64 grid/state comparison changes these splittings by
less than 2e-7 MHz, so numerical refinement does not cure the discrepancy.

`prepare_coaxial_water_control.py` constructs a declared phenomenological model
for an independent operator check. Using the experimental paper's fitted
117 cm-1 barrier and flexible distance law, with its reported fragment geometry,
LOCK gives a zero-J gap of 2.125 cm-1 and |delta(B+C)|=1.540 MHz, close to the
published 2.13 cm-1 and 1.5319 MHz. These are results from an experimentally
fitted model, not independent ab initio predictions. The comparison figure
is built by `build_exchange_splitting_figure.py` and records that distinction.

A reviewable proposal for twelve constrained Ic Opt/Freq calculations at the
same twelve angular targets has been prepared, preserving ten training and
two held-out points. The other geometry parameters would be relaxed and each
existing native checkpoint reused through the general Gaussian acquisition
owner's optional hash-verified `source_checkpoint`. This revised acquisition
was explicitly approved by the user ("approvo", 27 October 2026). A distinct
approved plan preserves the proposal hash and all twelve original targets,
and is running on verified Mac Studio with two eight-core workers. The native
source checkpoints passed SHA-256 checks before launch; their force constants
and wavefunctions initialize the constrained optimizations. The dedicated
incremental backup recognizes both Gaussian acquisition completion states and
the earlier source-acquisition completion records.

After reconnecting, the acquisition initially reported eight complete points.
The general collector now also recognizes Gaussian's successful "completed on
the basis of negligible forces" message. Its explicit collection-only mode
preserves the original acquisition provenance and cannot launch QM. A separate
actual-coordinate collection option retains the observed torsions, reports
target drift without relabelling fields at nominal angles, and leaves the
original target-tolerance check visible. Eleven points are now collected; one
has a 2.023e-5 rad target drift. Point p002 genuinely exhausted eighty Opt steps
and remains excluded. Both reserved validation points are available.

`fit_constrained_hydrate_source.py` transports the full acquired E/G/H and dipole
jets at the actual angular coordinates. All collected transverse Hessians are
positive. Small explicit quadratic stationarity corrections are below 0.007
cm-1. The first scalar models remain outside the reserved-point energy gate.

For physical integration trees, reflection reverses absolute dihedrals. Thus
displacement angles transform as q -> -2*q0-q, not generally q -> -q. The new
general `affine_periodic_hermite` KeyMaker family projects periodic features
onto this declared affine reflection and imposes reference E/G/H (and optional
full cubic) constraints in a linear null space. Geometry, symmetry, periodicity
and serialization audits are recorded independently. No synthetic electronic
observations or extra QM points are introduced. This family is dispatched by
the standard analytic-surface owner and deserialized by the standard periodic
surface reader. Current scalar fits still do not qualify for a final DVR.

The complete archived Ic parent F2/F3 has also been recovered with the native
Gaussian adapter and retained without mode deletion. Native Smith Eckart jets
and Hessian/coordinate-curvature terms supply the stationary-reference cubic
transport; Schur contraction supplies an optional relaxed scalar cubic anchor.
The full parent Cartesian tensors are archived separately from that contraction.
The user subsequently stopped p002 and explicitly requested that it be excluded
from the potential fit. Its process group was terminated on Mac Studio; logs
and checkpoints are preserved. Eleven completed points remain (nine training,
two reserved validation), in addition to the parent anchor. The general source
transport driver now accepts repeated `--exclude-point ID` declarations, so an
excluded field cannot silently re-enter a later fit even if its acquisition
record changes. The exclusion is retained in the source audit. All new analytic
function comparisons use these existing fields only, with no electronic jobs.

### User-accepted Ic scalar surface and nuclear-motion continuation

The user explicitly accepted the selected energy-validation errors +4.551920
and -3.629541 cm-1 and requested continuation. A separate case-specific KeyMaker
request retains the degree-10 affine-periodic model, ridge 1e-6 and derivative
length 0.04 rad, with an explicit 4.551921 cm-1 energy gate. The historical
2 cm-1 request and its failed report remain unchanged. This acceptance covers
the Ic scalar energy interpolation; it does not qualify derivative errors or
final SE corrections. A 9,221-point analytic probe finds no potential minimum
below the reference within the probed domain.

`prepare_analytic_exchange_path.py` evaluates this accepted function on an
archived Cartesian exchange path and projects onto the verified atom
permutation. The maximum energy change is 3.305583 cm-1; the resulting barrier
is 69.916959 cm-1. Native LOCK on that prescribed path gives a zero-J gap of
2.964604 cm-1 and transition-doublet magnitudes 1.483293, 2.191909, 2.860892 and
3.477051 MHz for upper J=2 through 5. Changing N128/M32 to N256/M64 changes these
by less than 5e-8 MHz. These are prescribed-path diagnostics, not the final
four-LAM results or a new SE fit. Experimental A/B assignment remains open.

`run_accepted_path_four_lam.py` prepares the next native LOCK pilot with three
independent terminal-H dihedrals plus the periodic water-exchange coordinate,
retaining the full rotation/internal metric and actual permutation symmetry.
Its remaining internal geometry follows the archived path. It reports boundary
population and explicitly excludes transverse ZPE and matched VPT2 subtraction;
these limitations cannot be absorbed into a final DeltaVib. All its integration
nodes evaluate the accepted analytic function; no new QM is launched.

The first H7/W64 pilot completed, with outer-grid-layer populations 0.00078,
0.00342 and 0.00016 for the three H coordinates; domain and grid convergence are
not established. Its initial automatic Ka/Kc selection jumped branches. The
general `recontract_saved_lam_basis.py` reuses the completed J=0 wavefunctions
and reports the lowest energy in each J/exchange sector, together with native
labels and parent purities. No nuclear calculation is repeated. Those pilot
branch splittings are 9.95--23.82 MHz for J=2--5, so they are not final spectral
predictions. In particular, the prescribed transverse geometry and omitted
transverse zero-point contribution require treatment before an SE correction.
The observed positive 17-mode Hessians and native complete mass metric give a
transverse ZPE increase of 34.910815 cm-1 at the pure-water 60-degree source
point. This source calculation uses existing fields, not additional QM; it is
not yet a fitted transverse ZPE surface.

### Ic transverse and numerical controls after energy acceptance

The accepted electronic function is unchanged. Eleven observed Hessians were
also projected in the mass-weighted null space of three intrinsic-H constraints
and a collective average of the two water dihedrals, using the full constrained
Lagrangian Hessian. The new general `constrained_transverse` owner returns all
17 frequencies, projected forces and explicit local stationarity corrections.
The collective reference/60-degree ZPE values are 14050.576454/14083.816292 cm-1,
a change of 33.239838 cm-1. These replace neither total thermochemical ZPEs nor
the electronic field. The earlier 34.910815 cm-1 block diagnostic has a different
partition/kinetic convention and is preserved separately.

A positive affine-periodic matrix-log model, with exact origin values and
optional weighted cubic first jets, was examined using the general
`affine_positive_matrix` owner. Its diagnostic benchmark did not qualify an
independent transverse field; hard first-jet fits were unstable. No such field
is used in the dynamics. A fixed set of three `periodic_kernel_field` functions
instead interpolates all eleven collective ZPE observations, with the origin
and global inversion enforced. The water input is the doubled collective angle.
Leave-one-out RMS values 80.99, 65.10 and 69.79 cm-1 explicitly preclude treating
exact interpolation as independent accuracy. Their nuclear-observable spread is
retained as a model diagnostic, not fitted to MW.

Uniform H9/H11 controls at fixed Dirichlet walls were not converged. The new
`active_metric_galerkin` owner contracts analytic Gaussian/Fourier derivatives
in the physical molecular volume measure, retaining every active/rotation
metric block. A full same-sector native resolvent is used for the quadratic
rotational tensor; 16/24 low-state finite-J contractions are inadequate here.
The P3/Q9/K8 and P4/Q11/K10 controls give central signed B+C sector differences
-0.119521 and +2.751417 MHz, respectively. These are diagnostic only. The larger
P5/Q13/K12 calculation is followed by `restrict_saved_spectral_basis.py`, which
reuses completed matrices for nested basis controls. No QM or completed nuclear
solution is repeated for those restrictions. A background file-copy process
archives progress until the explicit numerical-controls terminal stage. The
completed P5/Q13/K12 full-resolvent B+C differences are +0.753851, +2.129341 and
+7.133839 MHz for the short/central/long functions. Nested P4/K10 restrictions on
Q13 reproduce the independently assembled Q11 values within 0.0004 MHz. The
central P5/K10 value is +1.721569 MHz, so the water cutoff is not converged.
Separate P5/Q13/K14 and P6/Q15/K12 controls are running on Mac Studio, with
checkpoints and incremental backup. No new electronic jobs are involved.

The main manuscript and SI include the accepted electronic potential, the
prescribed-path splitting comparison, a four-LAM tangent figure and the
transverse/numerical qualifications. No new Ic SE or complete IR spectrum is
claimed. Existing Ib planar-parent VPT2 remains a separate native Mac job.

## Retained transverse frame and current energy qualification

The new geometry-only route retains the original 17 bath variables and changes
only the four active path labels to physical angles. `retained_bath_chart`
embeds those variables in an internal tree. Its effective transverse frame is
`B_eff(theta) = B_eff(0) exp(S(theta))`, so an interpolated matrix cannot change
rank. The 636 geometry replays contain no new electronic observations.
`prepare_retained_bath_chart.py` compares degrees 6 and 8; the latter has
maximum original-source errors 0.000166 in its natural-coordinate bath tangent,
0.00121 in the mixed second jet, and 0.00921 in the bath second jet. These are
coordinate-jet errors, not angstrom errors or experimental uncertainties.
Reference jets are exact to numerical precision. The geometry is approximated
between source points; retaining bath labels does not make that approximation
exact everywhere.

Raw periodic polynomial continuation of this frame fails outside its source
envelope. `periodic_continuation` therefore supplies an explicit C6 periodic
auxiliary argument map. It is the identity throughout the complete sampled
angular box, has bounded arguments outside it, and smoothly returns to zero at
the angular seam. This continues an auxiliary field; it does not restrict the
physical angles. Intrinsic hydrogen domains remain +/-90 degrees and the water
domain remains +/-180 degrees. Margins 0.1 and 0.2 are audited separately.
On the 1125-point wide grid both maps retain full rank, with maximum internal
Jacobian condition numbers 27.03 and 28.29. No geometry fails. The first and
second jets of the already fitted geometry change by only 2.2e-16 and 4.2e-15
on the 636 source-envelope replays. These last errors measure the continuation
operation, not the original geometry fit. The complete 24-dimensional mass
metric is positive at the independent audit geometries. Cartesian differences
audit active and retained-bath derivatives, including both odd bath directions.

`prepare_active_argument_map.py` fits the original four active amplitudes as
functions of physical angles, using geometry values and analytic derivatives
only. Degree 10 adds at most 1.16e-5 native response units and 0.00205 cm^-1
quadratic lowering error on the original 13 points; on all 636 analytic replays
the added errors are 0.000569 and 0.112 cm^-1. `bath_reparameterization` composes
the accepted field with this map through the full first/second chain rule.
`audit_active_bath_reparameterization.py` verifies those derivatives by
independent differences; halving the step reduces the derivative errors by
approximately four. All 17 bath variables remain in the field.

**The total potential is still unqualified.** Positivity of the bath Hessian
does not ensure a sensible relaxed scalar energy. The broad-domain audit finds
`E_frozen - g H^-1 g/2 = -467.42 cm^-1` at physical angles approximately
(-18.86, 10.74, -7.05, 51.42) degrees. This point is an analytic replay within
the componentwise source box, not an acquired electronic point. Including the
local 17-bath ZPE leaves its diagonal adiabatic energy 413.39 cm^-1 below the
planar value. Both continuation margins give the same result there; the issue
is not an outer wall or a periodic-seam artifact. The old relaxed water well is
approximately 47 cm^-1 deep, and provides no support for this additional low
region. No final spectrum, DeltaVib or SE fit is accepted from this model.

A six-case attempt to fit the relaxed scalar energy directly, using the same
source energies plus analytic lowering jets, also fails the reserved-point
gates. Those exploratory fits are archived outside the production source in
`interpolation_trials/wide_domain_20261025`; they are not adopted. Adding full
sextic features does not cure the problem. The next scalar/response model must
be qualified jointly over the physical domain, rather than accepting positive
Hessians or source interpolation alone. No extra QM points are authorized or
launched by this finding.

The old water path is recovered with its CSV SHA256 in
`existing_relaxed_water_reference.json`. `audit_physical_tail_reference.py`
compares it as a separate relaxed path. Its seven energies are below the
current frozen-bath water curve, as expected. They are neither inserted as
frozen-bath observations nor accompanied by an additional transverse ZPE.

### Explicit lower-energy sensitivity calculation

`energy_continuation` supplies a general C6 scalar continuation that is exactly
the identity above a declared join. Below that join, with
`t=max(join-E,0)` and `L=join-lower_limit`, it uses

    E_continued = join - t/(1+(t/L)^6)^(1/6).

The Ia request explicitly declares a join of -50 cm^-1 and compares asymptotes
-70 and -100 cm^-1. All 13 acquired scalar-plus-response energies exceed the
join, as does an open neighborhood of the parent. Their energy/gradient/Hessian
and parent Taylor field are therefore unchanged. These limits are motivated
by the approximately -47 cm^-1 relaxed-water well; they are continuation
assumptions, not a theorem establishing the global molecular minimum. They
must not be selected using experimental constants or silently adopted after
one calculation. Their influence on the wavefunction and observables is
reported explicitly.

`weighted_angular_galerkin` integrates over the complete fixed intervals
[-90,90] degrees for all three hydrogen angles and uses a full-period Fourier
basis for water. The intrinsic basis consists of orthogonal polynomials times
a Gaussian envelope and an exact wall factor. Gaussian quadrature is derived
from that positive weight on the complete physical interval; the envelope is
not an integration boundary. Total polynomial degree prunes the three-H basis.
`audit_weighted_angular_basis.py` checks the full-domain quadrature against an
independent moment rule, orthogonality, positive weak kinetic form and scalar
continuation derivatives. The first P4/q9/k3/w17 basis has 245 functions and
12393 nodes, overlap error 3.3e-15 and moment-node reproducibility 1.0e-15.

`run_angular_parent.py` records immutable requests and operator/source hashes.
The first comparison uses total polynomial degrees 4 and 6, intrinsic
quadratures 9 and 11, and Fourier orders 3 and 4 (periodic quadratures 17 and
21). Both use the same physical domains and compare both declared energy
continuations. The quadratic 17-mode bath is retained with cutoffs 0, 1 and 2;
its zero-point energy is generated variationally, never added separately.
The full rotational resolvent is evaluated in the contracted space. These
outputs require numerical convergence and matched VPT2 subtraction before
they can become final DeltaVib or SE results.

The user requested a new Ia SE refinement including the intrinsic NH2 and HCO large-amplitude dynamics and explicitly authorized new electronic calculations on 25 October 2026.

## Frozen electronic acquisition

- Oracle: `/home/enzo/JPCL_interMol/Ia_coupled_H_oop_20261025`.
- Remote coordinate preparation on Mac Studio: `/Users/vincenzobarone/morpheus_fam/Ia_coupled_H_oop_20261025`.
- 12 new revDSD-PBEP86-D3(BJ)/jun-cc-pVTZ E/G/H/dipole/Jacobian points: 10 training and 2 reserved, including the four already started under the superseded 72-point plan.
- Two workers, 12 cores and 24 GB per job. No electronic geometry optimization, isotope electronic jobs, or adaptive grid/midpoint jobs.
- Reuses the exact planar parent fchk (`5245fb00f19cf9a5b544465392ac48c2603e9181b2884f5d475ef254d5806dbe`).
- Native SWITCH -> ORACLE -> SMITH -> ESALC-I chart rebuilt at that physical reference, using the compiled primitive runtime already installed on Mac Studio.
- Four independent active directions are the origin dual of syn-NH, anti-NH and formyl-H signed heights relative to the formamide heavy-atom plane plus the C1/O2/O8/H9 water wag. Their scales are 0.18 A, 0.18 A, 0.18 A and 45 degrees. Finite displacements use the native nonlinear chart, not Cartesian hydrogen displacements and not exact globally linear physical-height coordinates.
- Complement: 17 native directions. Its origin projected Hessian is positive. Full chart and normal-to-active/bath map are retained.
- Only simultaneous reflection symmetry is assumed. Separate NH or water sign invariance is not imposed.
- The chart preflight passed all 12 selected frozen geometries and mirror checks; this does not constitute a qualified electronic surface or completed DVR.

`acquisition_plan.json` and `request.json` freeze the exact points and digest. `run_acquisition.py` refuses changed plans, unqualified geometries and implicit reruns of incomplete jobs. Outputs are aligned back to each frozen chart geometry before property export. Native results remain on Oracle and `backup_progress.py` copies completed and in-progress files into `oracle_copy/` every 45 seconds, excluding scratch and binary checkpoints. No scientific numerical calculation runs on the laptop.

## Required downstream sequence

1. Qualify all E/G/H/property sources, fit a parity-consistent analytic surface and transverse response/ZPE models using the fixed training set, and report the two reserved-point errors. A deficient fit does not authorize additional QM points.
2. Build the coupled four-coordinate Hamiltonian with the native internal/rotational mass metric, consistent geometric potential and transverse correction. Compare reductions to quantify intrinsic/intermolecular coupling rather than summing an isolated-monomer correction and the old water DVR.
3. Retain the full isotope-transformed parent field, then subtract the perturbative contribution matching the active subspace and mean-response convention at DeltaVib assembly. Include matched mixed-rotation terms as for the monomer; do not delete modes in field transport.
4. Solve parent and all eight observed Ia mass patterns with their own masses and transverse ZPE. Generate all dense grid values analytically, without new QM.
5. Examine the raw corrected inertial defect before any planar projection. Refit using the existing PCS4/NERD predicate limits and parent-priority rules. Compare AB/AC/BC and reassess D_wfree without assuming it will be recovered.

The existing manuscript and accepted fits remain the baseline until these steps are complete. No new SE results are claimed at acquisition launch.

## User-directed reduced design

The initial 72-point queue was cancelled before additional points could start. Its four existing electronic jobs were preserved and the new coordinator resumes their completed data without resubmitting them. The new cap is 12 total points. The remotely computed Hermite design identifies all 35 quartic active-coordinate coefficients after anchoring the reference E/G/H (rank 35, condition 105.64). This is an identifiability audit, not a surface-accuracy claim. Existing water-path and parent-field information remain available. Periodic functions must use physical angular coordinates, not an invented period for linear normal amplitudes. Physical short-range/endpoint behavior must be specified rather than inferred from an arbitrary high-order polynomial. A failed model qualification does not automatically authorize additional electronic points. Original 72-point manifests and coordinator files are archived with the `_72_superseded` suffix.

## Corrected curvature and transverse interpolation (25 October 2026)

The full Wilson-matrix audit exposed an inconsistency for referenced four-atom
linear bends: the second-derivative owner had used the unreferenced three-atom
gauge. The general correction is in `primitive_second_derivative.py`, commit
`ff249034`. `audit_native_curvature.py` compares every frozen Wilson row with
independent Cartesian differences on all 13 source geometries (reused origin
plus 12 acquired points). Maximum errors are 5.35e-6 and 1.34e-6 at steps 1e-4
and 5e-5 angstrom. No production numerical fallback or new QM is used.

Regenerating native E/G/H transport with that correction changes both surface
and bath fits. Earlier intermediate models are superseded, not adopted. The
39-feature periodic electronic fit now has training energy RMS 0.4329 cm^-1
and reserved energy errors -0.9164 and -0.6759 cm^-1.

The improved bath uses an anchored vector Gaussian-polynomial Hermite force
field and a reference-whitened matrix logarithm:

    H(q) = Lref exp(S(q)) Lref.T

This ensures positive transverse Hessians without fitting their eigenvectors.
The reference force jet through degree two and Hessian jet through degree one
come from the unchanged parent field and analytic chart curvature. Simultaneous
reflection is imposed separately for even/odd tensor components. Explicit
features preserve zero reference jets without cancellation of nearly equal
kernels. The general numerical owners are `matrix_dvr.hermite_features`,
`matrix_dvr.hermite_field` and `matrix_dvr.hermite_bath`; they contain no
formamide atom indices, electronic callback or geometry-specific adjustment.

Replay on Mac Studio using existing `analytic_4D/bath_source_polynomial.npz`:

```sh
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
IA_CAMPAIGN_ROOT="$PWD" IA_HERMITE_INTERACTIONS=1,2,3,0 \
IA_HERMITE_WHITEN=1 IA_HERMITE_FEATURES=1 IA_HERMITE_H_POLYNOMIAL=1 \
IA_HERMITE_HESSIAN=log IA_HERMITE_TAG=_stable_log \
/Users/vincenzobarone/.venvs/matrix/bin/python fit_hermite_bath.py
```

The selected force field has full four-coordinate Gaussian features through
degree 12, length 0.8 and relative ridge 1e-3. The matrix-log residual is an
additive single-coordinate degree-12 Gaussian field, length 5 and relative
ridge 1e-10. All lengths refer to training-extent-scaled native coordinates.
The 10 training / 2 reserved split is unchanged. Reserved points are used for
model comparison; they are not an independent uncertainty estimate after that
selection. Neither experimental constants nor SE residuals enter selection.

Current selected errors: reserved lowering +1.3357 and +0.7751 cm^-1;
training lowering RMS 0.3744 cm^-1; maximum response error 0.02328 native units;
maximum relative Hessian Frobenius error 0.02057. The energy and Hessian gates
pass, but the original response limit 0.020 is not passed. The user subsequently
accepted 0.0233 for the Ia transverse stage after a bounded refinement attempt.
This is a documented case tolerance, not a change to the general fitting owner.
The linearized Cartesian response
error is 0.00670 angstrom; this is not a finite relaxed geometry calculation.

`audit_hermite_bath.py` confirms serialization replay, exact reference jets,
reflection symmetry and convergent first/second analytic response derivatives.
At a scaled step 1e-4 their maximum difference errors are 1.05e-7 and 9.40e-7;
halving the step reduces the errors by approximately four. Those checks concern
the implementation, and do not override the failed source response gate.

## Accepted transverse model and coupled parent pilot

`refine_transverse_positions.py` compares a finite grid of separate even/odd
force-sector lengths, regularizations and derivative weights on the same
training data, keeping the qualified positive Hessian field fixed. Among 1296
sector combinations, none improves response while retaining reserved energy
errors <=2 cm^-1. A response error of 0.02085 is obtained only with a 2.5603
cm^-1 energy error and a 0.9924 cm^-1 training lowering RMS. The adopted model
therefore remains 0.02327785, now accepted by explicit user instruction.
`transverse_position_refinement_plan.json` freezes this comparison and records
the unchanged original 0.020 gate alongside the user-accepted 0.0233 limit.

`run_coupled_parent.py` starts the four-active/17-bath parent calculation through
the general `coupled_bath_galerkin` owner. The full q-dependent internal/rotation
metric retains all mixed active/bath kinetic blocks and the analytic volume
connection. The initial mean-geometry pilots are archived separately. The
current defined quadratic-bath pilot freezes the original metric at b=0 and
recenters b=b*(q)+c by an exact coordinate transformation with determinant one;
it does not require a finite mean geometry outside the local bath chart. The electronic
potential is the qualified frozen-transverse fit plus the same quadratic-bath
lowering; no bath ZPE is added separately, since it is generated variationally.
The zero-J model remains frozen in transverse metric displacement. Rotational
vertices are preliminary; no final rotational tensor has been contracted from
these pilots. This is a defined quadratic-bath model, not a final all-mode
VPT2 replacement or SE observable.

Sine products on fixed physical Dirichlet walls are evaluated at Gauss nodes.
Quadrature orthonormalization transforms values and their exact derivatives
together. The general owners `sine_galerkin.py` and `full_metric.py` contain no
atom-specific logic. `audit_parent_metric.py` independently checks the metric
derivatives, volume gradient, positive free kinetic form and orthonormality.
The initial parent pilot uses 81 primitive active sine products, contracts 12
active states, and raises the transverse total-quanta cutoff from 0 to 1 to 2.
The first 625- and 2401-point mean-geometry pilots have completed.
The current walls are diagnostic domains, not convergence claims. Any later
finite analytic continuation must be declared explicitly in its run request,
remain a diagnostic until assessed, and cannot trigger new QM samples.

### Explicit outside-source continuation diagnostic

The raw high-degree matrix-log interpolant becomes ill-conditioned outside
its fitted envelope. A direct larger-domain trial was rejected: its auxiliary
Hessians and kinetic pullback lost numerical positivity. Those results are
not used as molecular levels or DeltaVib. The standalone electronic periodic
surface remained finite (approximately -4.82 to 4840.56 cm^-1 on that trial);
the failure arose in the extrapolated bath, not the electronic data.

The general `field_continuation` owner provides an explicitly requested
diagnostic continuation. For each scaled argument u, its identity map is kept
exactly for |u|<=1. Outside, with t=|u|-1, it uses

    u_eff = sign(u) [1 + t/(1+(t/L)^6)^(1/6)].

This C6 map has finite asymptotes 1+L and is applied to the bath field arguments,
with the full derivative chain rule. It does not alter physical coordinates,
fit coefficients, any source value/jet, or the 0.02327785 source response error.
It specifies a bounded continuation assumption, not a molecular dissociation
limit. `audit_bath_continuation.py` verifies the unchanged source jets and first
and second response derivatives. Physical continuation accuracy remains open.

`run_parent_numerical_batch.py` freezes four sequential numerical cases: the
source-envelope reference, larger-domain quadratures 7 and 9 with L=0.1, and a
quadrature-7 sensitivity case with L=0.2. The larger finite walls are
q_H=(-2.5,2.5) on all three intrinsic directions and q_water=(-1.5,1.5).
Basis size, quadrature, bath cutoff, continuation descriptor, source hashes,
operator hashes and run status are retained. This numerical batch has no QM
callback. Isotope and final SE calculations follow qualification of this parent
operator, rather than interpreting a pilot spectrum as a final correction.

## Wide physical angular atlas and source-preserving transport

The native rectangular domains were too restrictive for the hydrogen motion.
The quadrature-13 diagnostic completed, but its first three excitation gaps
(270.64, 368.24, 387.65 cm^-1) still differ substantially from quadrature 9
(297.51, 458.83, 513.58 cm^-1). These are rejected convergence diagnostics,
not molecular assignments or final DeltaVib.

`internal_tree.py` supplies an ORACLE R/A/D integration chart with analytic
Cartesian first/second jets from the general primitive B/B' owners. It covers
the three intrinsic H dihedrals through +/-90 degrees and a full 2*pi water
rotation. This is an integration atlas, not a replacement for the SMITH
coordinate construction or the MORPHEUS fitting coordinates. The 12,393-point
geometry audit has no invalid configurations; collision energies still require
the potential, since geometric realizability alone does not exclude collisions.

Freezing the other tree coordinates would change the electronic acquisition
path. `MovingInternalTreeChart` instead represents that path by a bounded,
periodic vector field in the other 17 internal coordinates. Its source values,
first and second derivatives are obtained kinematically from the existing
native chart. All 13 geometries can enter this purely geometric construction;
no held-out electronic observations enter its coefficients. The source-only
path fit reproduces positions within 1.4e-6 angstrom and extends regularly over
the wide angular domain. Additional geometry/field replay points are analytic
evaluations, never electronic acquisition.

`rigid_covariance.py` restores the Cartesian identities H R = rotation(g) at
nonstationary geometries while retaining the supplied frozen-chart gauge.
This removes frame dependence from numerical rigid components without changing
any native internal gradient or Hessian. On the 13 acquired/reused sources,
internal changes are below 1e-17 hartree. The full path chain-rule conservation
errors are below 1e-10 cm^-1 after transport to the physical integration chart.
`field_pullback.py` contracts all 21 scalar-jet components, including gradient
times coordinate curvature; it does not select or delete field modes.

`periodic_hermite.py` evaluates its angular features stably as

    f_p(theta) = [2 sin(theta/2)]^p [cos(theta/2)]^(p mod 2).

Differentiation uses nonnegative powers of these two elementary functions.
This eliminates cancellation in high-order Laurent sums near the planar
reference. The scientific audit through power 12 and derivative order 4 gives
exact zero reference jets, Laurent equivalence within 4.3e-12 relative error,
and periodicity error below 1.5e-14. The independent Cartesian/energy jet audit
is in `audit_global_chart_jets.py`.

The unsmoothed electronic angular fit produces a spurious wide-domain minimum
near -12,760 cm^-1. `damped_periodic.py` adds a smooth, periodic analytic
envelope to the anchored higher-order residual. One finite comparison candidate
(intrinsic tail lengths 0.8 rad, water 1.5 rad, envelope power 4) retains the
reference E/G/H exactly, has held-out errors approximately -0.62 and -1.08
cm^-1, and has a -11.36 cm^-1 minimum on the wide diagnostic grid. This is a
qualified source-energy comparison, not independent validation of all tails.

Independent refits of the transverse field in the new chart were rejected:
they added excessive source error. `transport_accepted_bath.py` instead
transports the accepted complete local model algebraically. Its original
0.02327785 native response tolerance is retained in its original definition;
it must not be relabelled as a Cartesian error or used to qualify the global
continuation. `generate_analytic_transport_samples.py` replays that analytic
model over its entire native componentwise envelope. `periodic_fields.py` and
`fit_transported_bath_surrogate.py` compare bounded periodic continuations of
the transported model and explicitly distinguish added interpolation error
from the unchanged chemical source error.

`run_wide_domain_replay.py` runs a finite remote sequence and records source
hashes, owner hashes, stages and failures. The electronic budget remains 12;
no new electronic backend or automatic QM refinement is present. Domain,
basis, transverse continuation, matched VPT2 subtraction and isotope/SE results
remain separate qualification stages. Current wide-domain artifacts carry
`final_DeltaVib_ready=false`.

The full-envelope replay (636 analytic evaluations, no QM) exposed 62
nonpositive Hessians after re-truncation in the physical-tree transverse
coordinates. The 13 electronic sources remain positive. That re-truncation
is rejected: the selected continuation now retains the original 17 accepted
transverse coordinates and reparameterizes the four active paths only. The
original transverse Hessian stays positive by construction. Its compatible
moving-basis kinetic embedding must be transported before a new DVR can use
these potential coefficients; the physical-tree bath metric cannot be mixed
with the retained native bath field. This is an outstanding qualification,
not a completed new Hamiltonian or SE fit.

### Rejected parent trials, 2026-10-25

The retained-bath metric embedding and matched perturbative subtraction are
implemented, but neither parent nuclear trial is qualified. The fixed-bath
Galerkin calculation changes its ground energy by about 394 cm^-1 when both
basis and quadrature are enlarged; this is not a converged result.

`run_mean_adiabatic_parent.py` is an explicitly diagnostic alternative using
the same *decomposition* as the isolated-FAM protocol. This does not establish
equivalence of the Ia approximation or validate its continuation. It failed:
the extrapolated quadratic mean response greatly expands transverse tangents,
reduces transverse frequencies and produces an artificial ZPE well. The
floor=-70 cm^-1 pilot places 0.999312 of the ground probability outside the
source box. At the largest-probability node the mean-path ZPE is 11784.38
cm^-1, versus 14008.65 cm^-1 for the frozen path at the same active arguments.
The largest native response there is 8.40; at the reference it is zero.
This failure persists on the full angular domain and is not repaired by
changing the scalar BO lower continuation. In particular, positive transverse
Hessians and valid geometries alone do not qualify the coupled physical model.

The existing 0.02327785 source-response error measures a local interpolation
comparison only. It cannot justify these extrapolated mean geometries or ZPEs.
The next qualification must treat the transverse stiffness and its Cartesian
embedding consistently. A ZPE floor, narrower angular domain, or adjustment to
experimental rotational constants would not establish that consistency.

All new trial results retain `final_DeltaVib_ready=false`. No new isotope
correction or SE fit is adopted. The complete parent F2/F3/F4 remains archived;
mode selection occurs only when contracting the observable and matched model
counterterm. These trials require no new QM points.

### Cartesian normal-bundle correction

`cartesian_normal_bath.py` removes translation and instantaneous rotation
using a mass-independent Euclidean projector, and symmetrically normalizes the
retained transverse span. Its analytic first jet includes the changing rigid
projector and matrix square root. The potential force and Hessian are
transformed into this same *linear Cartesian* bath, retaining the full
gradient-times-B' connection term. Keeping a curved-coordinate Hessian while
changing the Cartesian embedding would define a different scalar force field.
All 13 transformed source transverse Hessians remain positive. The normal
frame derivative audit decreases by a factor of four on halving the step;
its reference error at step 5e-5 rad is 6.1e-10.

`fit_cartesian_normal_bath.py` and `fit_local_normal_bath.py` record rejected
direct source fits: respectively a bad global polynomial tail and poor
held-out response prediction. They are diagnostics, not accepted protocols.
`continue_predictive_normal_bath.py` instead re-expresses the already trained
local scalar model exactly at 13 analytic support locations. Every support
force, Hessian and force derivative is a *prediction* of the original local
model. In particular, no held-out electronic value enters the continuation,
although the already known held-out geometries specify support locations.

`PeriodicShepardHermiteField` uses positive periodic inverse-distance weights
and local Taylor corrections with analytic periodic damping. It reproduces
the supplied node jets through second order, without a large-degree global
polynomial. A matrix-log representation keeps transverse curvatures positive.
The default continuation is fixed at length factor 1.5 and weight power 3;
six predefined variants record continuation sensitivity. This is an explicit
global modelling assumption, not additional electronic information.

Against the two actual excluded electronic sources, the transformed predictive
model has lowering errors +0.5502 and +1.0850 cm^-1, maximum response-coordinate
error 0.006152 Angstrom in its orthonormal Cartesian frame, and maximum relative
Hessian Frobenius error 0.009317. The original 0.02327785 *native-coordinate*
response tolerance is not relabelled as an Angstrom error. On the 4459-node
wide diagnostic grid, the default BO minimum is -37.3209 cm^-1 and the largest
transverse response component is 0.3731 Angstrom. No energy or ZPE floor is
applied. Nuclear convergence and sensitivity still need qualification.

The mean embedding is now exactly the same linear bath model used for its
potential: x_mean(q) = x_path(q) + Q(q)b_star(q). There is no quadratic geometry
extrapolation in b. `adiabatic_rotation_partition.py` defines the reduced and
paired rotational counterterms from the corresponding mean-reference jets.
The full 21-mode harmonic field is conserved to 0.000671 cm^-1. The induced
mean-path plus fixed-origin paired partition does not variationally solve
the full transverse vibrational cross metric; this approximation is explicit.

`run_normal_parent_active.py` computes the full-domain parent diagnostic.
`precompute_normal_frames_batched.py` accelerates the same immutable request
with `tree_jet_batch.py`; it checks the original scalar Cartesian jets before
publishing identical chunks atomically. It adds no geometry source or QM job.
Its active-only spectrum is not a final hybrid correction: the paired DVR
term and matched VPT2 subtraction must be assembled and numerically qualified.

The first P4/q9/k3/w17 parent pilot has a ground energy +469.160 cm^-1
relative to its reference transverse ZPE, a first gap 12.459 cm^-1, and
transverse ZPE range 13937.12--15109.07 cm^-1. Its probability outside the
electronic source box is 0.4644: removal of the earlier collapse alone does
not validate that continuation. The paired rotational term changes by about
0.021 MHz between 180 and all 245 active states. Full-basis inclusion, denser
quadrature, active-basis convergence and continuation sensitivity remain
necessary before an isotope/SE result can be adopted.

The general mean-reference Cartesian first/second jet audit gives errors
9.8e-10 and 8.2e-9 at step 5e-5 rad, each decreasing by four on halving the
step. The original scalar and accelerated batched tree jets agree within
6.1e-15; batching changes execution cost only. Scientific numerical work and
these audits run on Mac Studio. Original electronic sources and completed
diagnostic artifacts are backed up locally.


### Explicit treatment of the remaining reflection-odd coordinates

The Ia reference has six reflection-odd vibrational directions. The selected
four angles leave two odd bath directions with normalized kinetic cross-block
singular values 0.89530 and 0.08100. An induced four-dimensional mean-path
Hamiltonian therefore does not provide a qualified separation for this case.
`schur_bath.py` conditionally partitions a complete quadratic potential and
its first jet; `run_odd_bath_parent.py` retains the two odd displacements as
harmonic oscillators coupled variationally to the four angular coordinates.
Only the fifteen even coordinates contribute an adiabatic transverse ZPE.
The complete six-coordinate kinetic cross blocks are retained. The physical
weak-measure option in `coupled_bath_galerkin.py` prevents applying the volume
connection twice. No new electronic point is acquired.

For the P4/q9/k3/w17 pilot with 40 contracted angular states, raising the
oscillator total-quanta cutoff from 8 to 12 changes the ground energy from
974.8473330 to 974.8463267 cm^-1 relative to the reference fifteen-mode ZPE.
The first gap changes from 20.9556086 to 20.9557007 cm^-1. The rotational
tensor diagonal changes by +0.129, -1.241 and -0.508 kHz. All six odd reference
frequencies agree with the complete Cartesian field within 0.000671 cm^-1.
These are oscillator-basis diagnostics, not final hybrid DeltaVib values.
Angular contraction, quadrature, continuation sensitivity and the matched
VPT2 plus fast-bath rotational counterterms remain unqualified. The old
qualified Ia isotope DVR/SE result remains the manuscript baseline.


### Physical mean tree and complete parent reference (2026-10-25)

The current candidate evaluates finite transverse offsets with the exact
physical R/A/D tree inverse. The four integration dihedrals remain fixed;
a Cartesian Taylor displacement is no longer used to realize their mean
geometry. This is a nuclear integration map. MORPHEUS structural refinement
continues to use its KeyMaker ORACLE/SMITH ESALC basis.

`matrix_dvr.adiabatic_reference.minimum_reference_quartic` contracts the
complete parent F2/F3/F4 with the matching reference-Eckart Cartesian jets.
The second mean response includes the entire transverse cubic block.
The transverse Hessian first and second derivatives include the complete
archived quartic model. No field mode is removed. A reference-Eckart transport
must be supplied when that is the section in which the source field is given;
using fixed-tree Cartesian jets for such a field is inconsistent.
The parent six-odd-mode closure is 1.12e-7 cm^-1. The native and Cartesian
whole-field retained alpha tensors agree within 4.29e-7 MHz.

`mean_tree_bath.py` supplies exact mean geometry and mixed jets;
`response_bath.py` parameterizes bounded analytic transverse responses.
The 21-mode parent field is preserved independently of the four angular
coordinates, the two explicit harmonic coordinates and the fifteen even
adiabatic coordinates. Source energies for the centered scalar use local
quadratic Taylor minima, gradients and Schur Hessians; these are quadratic
approximations, not additional optimized QM geometries. Their approximate
gradient/Hessian rows have lower fitting weight than their energies.
The selected positive periodic scalar has training-energy RMS 0.09182 cm^-1,
held-out energy errors +2.4794 and +2.6162 cm^-1, and a searched minimum
-42.4944 cm^-1. Its PSD optimizer is converged with gradient residual
3.23e-14 after semismooth Newton refinement. No measured rotational
constant enters this scalar or response fit.

`projected_bath_rotation.py` supplies the constant fast-bath paired rotational
resolvent directly in the contracted angular/oscillator space. It agrees with
the previous complete-eigenstate implementation within 3.91e-14 MHz.
Its harmonic counterterm must be subtracted with the same model's reference
metric and rotational completion. Neither its virtual part alone nor an
unmatched reduced VPT2 term is a hybrid vibrational correction.

`profiled_angular_quadrature.py` changes positive integration nodes and weights
without changing the physical interval or trial basis. A constant-profile
check gives overlap error 1.16e-14. Axial profile adaptation by itself did not
qualify the earlier Cartesian mean model and is not the default candidate.
All failed interpolation/embedding benchmarks remain diagnostics. No new Ia
isotope DeltaVib or SE result has yet passed complete nuclear convergence;
the manuscript has not been updated with these candidates.

The local stable fast-bath ground rotational tensor is contracted by
`matrix_trinity.stable_ground_rotation`, in its original Cartesian body frame.
Its covariance, cubic mean displacement and virtual paired terms agree with
the complete stable modal-alpha contraction to 9.81e-13 MHz in the reference
and populated displaced-point audit. `integrate_variable_fast_rotation.py`
evaluates this frozen model on every nuclear quadrature node and subtracts
its reference value. The pure-fast native cubic is held at its parent value;
the local Hessian and physical metric vary. This approximation is explicit.
`reweight_variable_fast_rotation.py` reuses the same observables only for
identical geometries, masses, electronic functions and quadrature nodes.

`matrix_dvr.inertial_rotation_curvature` supplies the physical inverse-inertia
second derivative in any smooth Cartesian body section. It is separate from
the positive Schur completion of a linear Coriolis vertex. The explicit
oscillator's covariance must contract this curvature along the DVR state,
with a matching retained harmonic reference subtraction. The application
`integrate_odd_inertia_curvature.py` implements that contraction; its reference
audit agrees with the existing Eckart inertial-curvature owner within
2.78e-17 cm^-1. These additions change observables, not the electronic source
field or its fitted scalar potential.

The optional real sine/cosine Fourier representation spans exactly the same
space as the complex exponentials. Tensor-product Grams are evaluated from
their small axis Grams, physical-measure Grams are transported in coefficient
space, and identity basis maps are not multiplied as dense matrices. The
Hamiltonian recognizes exact real/pure-imaginary factors without discarding
small components, and groups contributions with identical oscillator factors
before its repeated matrix-vector products. `projected_grid_actions` applies the full projected operator
to state columns without forming the unnecessary dense operator first.
The 47,775-dimensional Ia comparison gives a maximum energy difference of
2.32e-11 cm^-1 and rotational-tensor difference of 6.61e-10 MHz. This changes
the numerical representation, not the model or trial space.

`prepare_complete_isotope_fields.py` retains the complete common native
F2/F3/F4 and all isotope-specific force/metric tensors. Its geometry-only
step-halving audit changes modal quartics by at most 1.13e-6 cm^-1; the
independent rotational second-metric audit differs by at most 7.2e-10 cm^-1.
All 21 modes, including the unstable reference mode, remain in these fields.
The existing KeyMaker `trinity-isotope-full-field-transform.v1` route is also
executed on the Cartesian archive with its conservative `explicit_zero_model`
coverage declaration; tensor transport does not create additional electronic
measurements. Any omitted observable rows belong to the subsequent DeltaVib
contraction. `precompute_isotope_mass_fields.py` rebuilds only the nuclear
metrics and transverse zero-point contractions on the shared analytic grid.

`correlated_angular_basis` optionally dresses the trial functions with a
positive correlated Gaussian and a periodic sine-dependent center. Its
analytic momentum actions are replayed by `frozen_angular_basis` with hashes
of both the envelope and its owner. The integration nodes, physical domains,
potential and source observations are unchanged. Independent differences give
a maximum momentum derivative error of 1.16e-10; the identity envelope agrees
with the original functions and momenta within 1.78e-15 and 8.89e-16.
`IA_ODD_STATE_COUNT` selects how many nuclear levels to compute (default six).
Isotope ground-state corrections require only one; this does not truncate the
space used by the subsequent rotational response resolvent.

The vectorized Smith mass-Eckart jets and DVR rotational curvature evaluate
the same analytic derivatives as their scalar owners. The parent/D_wfree
audit gives second-geometry-jet error below 8.33e-16 and rotational-metric
curvature error below 8.89e-16 cm^-1, with a measured fourteenfold speedup.
`precompute_isotope_observables` caches the complete local fast-bath tensor and
explicit-oscillator inverse-inertia curvature for each mass set. The combined
assembler validates the source model, reference and masses before contracting
these grids with the saved nuclear state, then subtracts their matched
reference terms. Numerical basis convergence remains a separate requirement;
cached observables alone do not qualify a new semiexperimental fit.

### Ic conditional exchange-centroid refinement (27 October 2026)

`prepare_path_rotational_remainder.py` keeps the complete 21-mode native
parent Hessian/cubic and subtracts only the rotational observable of the
four-angle local model. Its local force jet uses the same exchange-projected
analytic BO scalar as the spectral Hamiltonian, rather than the frozen
full-field restriction. The reference gradient corresponds to a quadratic
stationarity displacement below 1e-5 rad. A constant reference remainder is
an explicit approximation: variable transverse rotation and relaxation have
not been qualified by this step.

`solve_saved_full_J_branches.py` reuses saved contractions and solves the
lowest finite-J branches with every supplied active state. Matrix-free block
actions and a diagonal preconditioner avoid truncation to the lowest water
levels; numerical residuals are checked explicitly. For P6/Q15/K12, each
sector uses 1092 or 1008 active states and up to 12012 product states. Adding
the reference remainder before this solution preserves all its off-diagonal
rotational elements. No electronic point or source interpolation is repeated.

`fit_exchange_centroid_se.py` reduces these branches with the fixed-A rotor
Hamiltonian used in the experimental analysis, records its frequency
representation residuals, and refines the arithmetic B+C centroid. The native
bounded MORPHEUS owner now accepts a validated orthogonal residual projector,
reports its experimental rank, and retains original covariance metadata.
The rank-one B+C projector is an explicitly declared deterministic objective,
not an invented experimental covariance. A is not treated as an observation;
the theoretical fixed-A reduction supplies no vibrational correction to A.

The finite-J central model's rotor representation residuals are below 0.05
kHz at P6. With parent priority 1000 and nineteen physical predicates bounded
by 0.003 A and 0.5 degree, the NERD centroid residual is -0.218998 MHz at
P5/Q13/K14 and -0.040587 MHz at P6/Q15/K12. Both water orientation dihedrals
are included: bond-angle predicates alone permit excessive orientation shifts
near the nearly collinear water bisector. The NERD P6 N--Ow distance is
3.019766 A, at its +0.003 A bound; aligned all-atom geometric RMS is 0.010562 A.
PCS4 residuals remain +27.843791 and +28.145970 MHz with the same limits.
All four fits satisfy the native KKT criterion and every physical bound.

These results do not qualify a final Ic SE structure. Only one independent
experimental combination constrains a complete, predicate-supported geometry.
The central P6 sector difference magnitude is 3.104672 MHz versus observed
1.5319 MHz; fitting its centroid does not fit its splitting. The P5/P6 centroid
corrections differ by 0.302179 MHz, and the transverse-function uncertainty
remains. Original failed J=0 tensor-only and incomplete-predicate controls are
retained as diagnostics, not silently substituted for the conditional fit.

#### Starting geometry versus predicate centers

The benchmark accepts `predicate_geometry` and `predicate_reference` separately
from the initial ORACLE geometry. Atom identity and ordering must match; the
default remains the initial geometry. Reports identify both inputs and their
unrefined rotational constants explicitly. This permits a controlled comparison
of different starts under one identical physical predicate problem.

For Ic, the source PCS4/NERD Cartesian blocks already differ by 28.44349 MHz
in equilibrium B+C. Their C--N--Ow angles differ by 1.44789 degree and their
water dihedrals by 6.52193 degree, so their 0.5-degree predicate neighborhoods
do not overlap. With common PCS4 centers, either start converges to a
+28.145970 MHz residual (final aligned geometries agree to 4e-13 A RMS).
With common NERD centers, the two residuals are -0.040579 and -0.040587 MHz
(geometry RMS difference 7.1e-8 A). All four native fits converge within bounds.
The previous contrast therefore measures the choice of theoretical predicate
centers, not a failure to converge from PCS4 or evidence of superior NERD
electronic accuracy. No acquisition or DVR calculation is repeated.

#### Ic consistency corrections and withdrawal of structural interpretation

The 0.03414 A distance-only displacement is rejected as a structural solution.
The agreed distance/angle predicates remain 0.003 A / 0.5 degree. The earlier
centroid fits are retained solely as optimization diagnostics.

`TerminalAnglePath` now realizes terminal dihedrals around the instantaneous
path axes and centers, retaining their complete path derivatives. The
prescribed-reference-axis construction missed requested angles by up to
0.001756 rad. `audit_prescribed_path_geometry.py` distinguishes that diagnostic
from the corrected embedding: all twelve realized active coordinate checks
now agree within 1.2e-14 rad. Independent derivative errors at a 5e-5 rad step
are below 3.5e-9. The metric and perturbative reference subtraction share this
same owner. Existing spectral contractions cannot be overwritten by a changed
model; changed models require distinct output directories.

The same source audit shows pointwise relaxed-minus-prescribed B+C changes
from -60.66 to +341.33 MHz. These are not nuclear expectation values. An
electronic relaxed scalar paired with a prescribed geometric path therefore
needs independent qualification of the transverse response.

`fit_cartesian_path_response.py` evaluates finite-source Cartesian and complete
native-coordinate Hermite response models, retaining the full parent implicit
second jet and source-Hessian first response jets. Algebraic exchange and
reflection copies do not increase the QM sample budget. The tried models have
excluded-source Cartesian errors of 0.36--1.02 A and are rejected. Their exact
node interpolation is not validation. Propagation requires an explicit
geometrical acceptance criterion, a positive qualification report and matching
field hash; an unqualified response is rejected before grid construction.
Reference-only nonzero cubic information is not advertised as acquired
nonreference second response jets.

`audit_active_transverse_kinetics.py` preserves the complete field and audits
the static mean-path separation. Ic has normalized kinetic cross singular
values 0.958955, 0.415275, 0.266746 and 0.007166. Omitting these blocks shifts
the union of harmonic frequencies by up to 193.1787 cm^-1; retaining them
closes all 21 frequencies to 1.94e-11 cm^-1. The complete transformed force and
mass matrices are saved for coupled replay. A fixed rotational remainder does
not by itself restore this dynamical coupling. A final Ic DeltaVib and SE
require a qualified coupled nuclear treatment; neither a small predicate-fit
residual nor a larger equilibrium intermolecular distance resolves this issue.

#### Complete coupled reference and local nuclear control

`matrix_trinity.covariance_adapted_bath` rotates the dimensionless full normal
coordinates so that the original four active coordinate observables depend
only on the first four oscillator axes. The other seventeen coordinates remain
explicit. The full harmonic Hamiltonian has number-conserving mixed terms;
its vacuum and complete one-quantum spectrum are exact already in a small
product space. This is an integration basis, not a replacement for the native
ORACLE/SMITH ESALC coordinates of a MORPHEUS geometry fit.

`run_covariance_coupled_reference.py` quantizes that reference on the verified
remote host and can add the existing analytic relaxed scalar minus its own
active harmonic reference. No new electronic sampling is possible. For Ic,
all 21 quantum frequencies close to 2.3e-12 cm^-1 and the harmonic vacuum
residual is zero. The second NH2 dihedral variance is 0.06259 rad^2 rather than
0.02762 rad^2 in the static separated approximation. Neither field modes nor
their isotope transformations are deleted.

`prepare_complete_local_rotational_jets.py` supplies the complete local Eckart
rotational and Coriolis jets. `solve_local_coupled_rotational_response.py`
retains the full contracted resolvent and subtracts the matching harmonic
observable. Position products use exterior one-quantum intermediates before
restriction. The rotational calculation requires at least two quanta in each
factor: a one-quantum bath is adequate for harmonic energies, but omits part
of the quadratic Coriolis response. The exploratory Q1 rotational result is
explicitly rejected in the campaign qualification summary.

With P4/Q2 the local anharmonic-minus-harmonic B+C contribution is +4.90335
MHz; increasing analytic quadrature 13 to 17 changes it by 0.000071 MHz.
P5/Q2 gives +5.07038 MHz. These are local frozen-metric controls with unwrapped
angular coordinates, not final DeltaVib or an SE solution. They do not remove
the rotational discrepancy. No exchange-sector gap or microwave splitting
can be obtained from this local representation. A qualified global treatment
must retain the correct physical water-exchange boundary conditions, changing
metric and transverse response; further local basis refinement does not supply
those missing ingredients. The 0.003 A / 0.5 degree predicates remain fixed.

#### Water exchange acts on the transverse basis as well

The identity-fiber Fourier replay is a rejected structural model. Transporting
the complete transverse normal space around the archived half-period gives
an endpoint determinant of -1. A continuous proper frame rotation cannot turn
that endpoint into the identity on every oscillator. The geometrical water-H
closure alone therefore does not justify selecting even/odd rotor indices
while leaving every bath function invariant.

`matrix_dvr.periodic_normal_frame` transports the full Cartesian normal space,
closes its proper rotation, and retains the necessary bath reflection. Its
initial frame can be the complete parent transverse normal modes. For Ic the
reflected axis is chosen as the mode with 0.9908 overlap with the water
antisymmetric stretch (3936.577 cm^-1); all other modes remain present.
Choosing an atomic stretch direction instead of a normal mode introduces
artificial large off-diagonal force terms in an otherwise constant-force
continuation. The normal-mode frame avoids that artifact without deleting
any original mode or coupling.

`audit_exchange_bath_transport.py` uses the original complete Cartesian F2,
properly rotates it into the integration frame and projects reference tangents
into the Eckart vibrational space. It does not reconstruct the Cartesian
field a second time from a transported native Hessian. All 21 Cartesian
frequencies close to 3.5e-7 cm^-1, the complete metric permutation closes to
2.8e-13 cm^-1, and the normal-frame orthogonality error is below 5e-15.
The original terminal-H profile can be preserved when reusing the archived
torsion energies; silently resetting those terminal angles would change the
sampled geometries while retaining their old electronic energies.

`matrix_trinity.twisted_rotor_basis` restricts the *product* of rotor parity
and transverse oscillator permutation parity. Its symmetrized force/kinetic
matrices define a trial basis only; exchange-odd coefficient fields are kept
in the Hamiltonian with odd Fourier harmonics. `run_twisted_path_bath.py`
checks sector leakage and Hermiticity before solving. The identity-fiber
driver and its rotational extension now require an explicit diagnostic flag
and cannot serve as the physical exchange calculation.

The existing KeyMaker affine-Hermite owner now accepts an explicit mask of
which derivative observations actually exist. This permits the energy-only
torsion archive to retain its true parent Hessian anchor without inventing
gradients or Hessians at the other points. The default complete E/G/H input
contract is unchanged. The eight-point Ic archive reserves both +/-22.5-degree
energies: the selected fourth-order trigonometric function has maximum
excluded-point error 0.02830 cm^-1, training energy RMS 0.00180 cm^-1, and an
exact parent curvature. Dense potential values are generated by that function
through `dvr-sparse-analytic-fit.v1`; no electronic jobs are launched.

`solve_twisted_path_rotation.py` reconstructs the same complete Cartesian
metric used by the zero-J model. It retains the full physical exchange sector
in each rotational resolvent, contracts the original Cartesian F2/F3 background
without deleting vibrational rows, and uses the matched local model correction.
The default freezes fast fibers in their instantaneous reference-path Eckart
tangent frame. Raw body-fixed fast tangents are retained only as an explicit
diagnostic. Off-diagonal rotational elements are retained through tensor
diagonalization. These calculations still use a harmonic intrinsic-H and
transverse displacement potential, frozen off the acquired torsion path;
they are qualification calculations, not final four-LAM DeltaVib or SE fits.

#### Smooth exchange closure and complete transverse force

The proper closing rotation uses a smooth flat-endpoint schedule. Closing
only frame values with a linear rotation is insufficient when that rotation
does not commute with the required transverse reflection. The archived Ic
first kinetic jet now closes at the exchange seam to 7.4e-9 cm^-1.

`matrix_dvr.moving_reference_field` pulls back the entire stationary Cartesian
F2/F3 field, including every second-geometry curvature term. The reference
Hessian closes to 2.4e-10 cm^-1 and the complete rotational correction tensor
is invariant to 3.6e-10 MHz. This transformation makes no active-mode deletion
or observable-specific subtraction.

`matrix_trinity.mean_force_dressing` contracts the complete potential and
kinetic force jets on the saved physical exchange wavefunctions. Its paired
DVR-minus-harmonic contraction supplies a leading transverse mean displacement
and the corresponding reference linear-inertia response. Exchange-odd
coordinate expectations vanish by symmetry; their source field components
are retained. `dress_transverse_mean_force.py` reports its independent parent
closure, approximation scope and source hashes. The Ic parent rotational
closure error for this channel is 0.00196 MHz. This does not qualify the whole
anharmonic displacement model.

At P3/K8, increasing transverse occupation Q2 to Q3 changes the dressed B+C
centroid from 4037.88904 to 4037.88822 MHz. The experimental arithmetic centroid
is 4033.69205 MHz. The remaining +4.19617 MHz and the unresolved sector
separation must not be hidden by reporting a final SE structure. The harmonic
intrinsic-H displacement potential and reference linear transverse inertia
remain explicit limitations. Further basis controls evaluate the analytic
model only and launch no new electronic points.
The P4/Q2/K8 control gives 4037.89287 MHz after transverse mean force,
a 0.00383 MHz change from P3/Q2/K8. The residual persists at about +4.20 MHz.

`fit_exchange_centroid_se.py` accepts complete observable tensors directly,
without adding an already included background a second time. Such fits are
conditional structural sensitivity calculations until the input DeltaVib is
qualified. Every orientation predicate must accompany the distance and angle
predicates; a fit without water dihedrals cannot demonstrate the requested
0.003 A / 0.5 degree geometry bounds. A fixed experimental A and a theoretical
zero-J exchange gap do not constitute additional measured structural data.

The centroid driver explicitly selects `observable='rotational_constants'`.
The native default is inertia moments: applying a sum projector there would
select I_B+I_C, not B+C. Earlier centroid refinements made with that default
are withdrawn as B+C optimizations. With the corrected MHz observable and
all nineteen predicates, P3/Q3/K8 gives residual +0.000359 MHz with NERD
centers and +21.296585 MHz with PCS4 centers. P4/Q2/K8 gives +0.000360 and
+21.301234 MHz. The NERD N-Ow distance changes by +0.002603 A, inside the
agreed band. Its individual B/C deviations remain about -9.982/+9.982 MHz;
the rank-one sum constraint does not validate those constants separately or
resolve the exchange splitting. None of these conditional fits supplies a
full experimentally determined SE covariance.

### Final Ic reference and splitting assessment

The user restored the original PCS4 dihedrals. The rigid-water NERD-dihedral
trial is preserved but not adopted; it worsened the conditional centroid
residual to +29.94560 MHz. Original PCS4 remains a reference anomaly under
the current correction, not a proven electronic-structure error.

The P3/Q3/K8 signed B+C difference has direct diagonal contribution
-1.548652 MHz and virtual contribution -6.297622 MHz in the common parent
frame. Full tensor diagonalization gives -7.986776 MHz and the leading
mean-force replacement gives -9.590185 MHz. These pieces cannot be dropped
independently. The measured component-difference magnitude is 1.531900 MHz.

The generic `unfactored_rotation_operator` retains every supplied nuclear
state and rotational vertex for a direct finite-J control. The twisted-path
driver checkpoints that calculation with `--finite-J-control-max`.
P3/Q2/K8 gives a J=2 transition separation of 16.467689 MHz before the
separate mean-force dressing; its quadratic tensor gives 15.925315 MHz,
versus 3.0573--3.0632 MHz observed. Residuals are below 8e-10 cm^-1 and
parent-band weight exceeds 0.9985. Quadratic reduction does not explain the
excess. The virtual response of the approximate global model is critical;
the separate roles of harmonic intrinsic-H potentials, frozen off-path
metric and linearized transverse response remain unresolved.

`matrix_rovib.exchange_effective` and `assess_effective_exchange.py` provide
an explicitly phenomenological control with two exchange constants and a
reserved J=5 progression. This calibration changes neither geometry nor
the structural centroid and is not an ab initio resolution. No new electronic
points, field-mode deletion or independent splitting prediction is claimed.

### Mechanical adiabatic approximation: verified finite-J improvement

A subsequent, explicitly different model uses
`matrix_dvr.adiabatic_rotation.mechanical_rotation_tensor` and the driver's
`--adiabatic-mechanical` option. The Schur complement removes the quadratic
coordinate-frame completion together with the virtual response. The matching
local mechanical counterterm is subtracted from the complete parent VPT2
background before adding the DVR mechanical average. This is a declared
adiabatic approximation, not an exact simplification of the previous model.
`--sector-fixed-rotation` includes the paired transverse mean-force tensor
once in the complete-product finite-J check, validating its field hash.

Three basis choices give signed B+C differences from -1.532226 to
-1.532285 MHz, versus observed magnitude 1.531900 MHz. The finite-J2--5
doublets are 3.058592, 4.582967, 6.101434 and 7.612021 MHz, respectively;
deviations from experimental hyperfine-range midpoints grow from -1.66 to
+29.07 kHz. No splitting parameter was fitted. NERD conditional centroid
refinement gives +0.18 kHz, original PCS4 +16.03 MHz, but individual B/C
deviations and the rank-one structural information remain limitations.
The numerical verification and scope are recorded in
`docs/reports/formamide_water_adiabatic_rotation_20261027/`.
