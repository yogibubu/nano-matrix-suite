# Three-tier vibronic model in common internal coordinates

## Physical model

Use one identified internal-coordinate geometry map for both electronic states, and evaluate both frozen native potentials at the geometry supplied by that map. Coordinate order, units, wavefunction measure and kinetic operator must be common. The kinetic metric depends on geometry; it is not replaced independently on each electronic surface without a declared approximation.

Declare a disjoint, exhaustive partition for each common vibrational space:

1. **Coupled anharmonic blocks C1, C2, ...:** retain the full selected potential and the supplied kinetic operator inside each block. Use the existing native Hamiltonian and variational/dynamics tools. There may be several mutually independent coupled blocks.
2. **Independent anharmonic modes D:** solve 1D potentials and retain both their energies and wavefunctions.
3. **Harmonic modes H:** use exact harmonic ladders and analytic overlaps.

The partition between these tiers is separate from the choice of coordinate mixing or retained interblock couplings. Mode numbers in the two separate normal-mode frames must not be identified by index alone. Transport both electronic models into the common chart before selecting C/D/H. The required common active rank is determined from both states; it need not equal the separate-state active dimensions automatically.

In a common coordinate representation, explicit Duschinsky overlap rotation is replaced by the Hamiltonian's coordinate couplings. Retain equilibrium displacements, different diagonal curvatures and the associated changes in electronic energy origins. Coordinate transformation does not itself make every residual coupling small.

## Independent coupled blocks

For electronic state s, the zeroth-order model is
`H_s = E_s,ref + sum_b H_s,b`, with interblock couplings omitted. Each block
may contain several fully coupled anharmonic modes, one anharmonic mode, or
one harmonic mode. Use one partition for both electronic states: a strong
coupling or resonance on either surface can require merging blocks. Coordinate
and kinetic couplings enter this decision, not only potential coefficients.

Block potentials are anchored to the shared reference geometry so that the
electronic reference energy is counted once. If constructed from slices of
the full potential, subtract its reference value from every slice and retain
that reference value once outside the sum. Document any linear terms,
geometry-dependent kinetic terms and interblock terms excluded by this
approximation. A separable potential alone does not imply a separable kinetic
operator in internal coordinates.

With a separable Hamiltonian and constant electronic coupling, energies add,
vibrational overlaps multiply, and the weighted transition spectra convolve.
Diagonalize each block separately and use the existing positive convolution;
the full product Hamiltonian need not be built. Dense diagonalization then
costs approximately the sum of the cubes of individual block dimensions,
rather than the cube of their product. Spectral convolution and its grid
remain additional costs. Coordinate-dependent transition operators require
their own operator decomposition and are not covered by the current Condon API.

The existing `CommonCoordinateBlock` sequence already allows multiple entries
with tier `coupled`; no new block solver or keyword is required. Interblock
couplings can be omitted at this declared approximation level, treated
perturbatively when qualified, or recovered by merging affected blocks.
Neglect is assessed against the rate: compare a selected merged block with
the separated calculation under identical broadening and converged numerical
settings. Assess energetically populated/accessible states and both surfaces;
small low-energy frequency shifts alone do not bound high-energy rate errors.
Report tested mergers and remaining untested couplings explicitly. No default
numerical threshold or automatic molecular partition is introduced here.

## Weak quadratic couplings

### Current 4-pyrone extension selected by the user

Preserve the original three-mode calculation and its existing global harmonic
Duschinsky overlaps. On S0 the original core C is modes 20,22,23; the next
selected group N is modes 17,21 (all labels here are one based). Treat C union
N as one coupled anharmonic block, including interactions between the new
modes and interactions of the new modes with the original core. Independent
four-mode increments do not recover those simultaneous interactions.

Extend the anharmonic coupling scope only inside this joint block. Existing
global harmonic mixing is retained. For the 22 remaining S0 modes, the first
choice is the independently prepared anharmonic 1D eigensystems; their full
molecular overlap integration is pending. The T1 three-mode source (10,19,23)
and its existing coordinates remain unchanged at this preparation stage.
S0 mode indices are not automatically transferred to T1.

In the current dimensionless modal representation, the incremental potential
over the existing core model is
`V_ZAFF(C,N,0)-V_ZAFF(C,0,0)-sum_i_in_N(w_i*q_i^2/2)`.
This replaces the new modes' harmonic potential once and retains all native
couplings inside C union N. It vanishes at N=0, preserving the original core
potential on that slice. Add independent corrections outside the block by
subtracting each mode's existing harmonic potential once. All native slices
use the same electronic energy origin. This current constant-modal-kinetic
construction does not complete the common-internal-coordinate metric work.

Preparation uses `prepare_added_native_block.py` and the existing native
Hamiltonian projector. Its two-mode eigensystem is intended as a component of
the contracted core-times-added-block representation. It is not an independent
block approximation that drops the core/new-mode interaction. Existing
`ContractedModeProduct` can consume an added-block spectrum and weighted
multivariate quadrature functions; no full five-mode product matrix should be
allocated before its resource budget and contraction controls are checked.

The initial two-mode preparation did not assemble the joint five-mode Hamiltonian or
compute its rate. The potential inclusion-exclusion audit measures native
core/group and within-group interactions on declared finite displacements;
it does not bound the FGR error or establish a converged five-mode basis.

The subsequent `run_joint_native_block.py` calculation has now coupled the
saved S0 core to the 17–21 block using `ContractedModeProduct.project_quadrature`.
The residual is `V(C,N)-V(C,0)-V(0,N)+V(0,0)`; it includes the full native
interaction between the two blocks. The existing core Hamiltonian is retained.
The first finite model uses eight added-block levels from a total-occupation-4
HO expansion, GH orders 48/8 on core/added coordinates, and a 34000 cm^-1
core-plus-added reference-energy ceiling. It has 9007 contracted states and
5855 computed joint eigenlevels in the required Gaussian window. The added
block's first eight energies differ from the occupation-16 preparation by at
most 0.41214 cm^-1. This controls some 2D energies, not the five-mode rate.

At 16 independent importance replicas of 128 samples, the connected finite
model gives 95095.43 +/- 4197.25 s^-1 (larger of replica and iid standard errors).
The same finite model with the core/group interaction removed gives
61953.31 +/- 2809.01 s^-1. The paired coupling contribution is
33142.12 +/- 2367.57 s^-1. These comparisons retain the same harmonic
Duschinsky spectators and Gaussian width. They do not establish convergence
against additional block levels, quadrature, contraction energy ceiling or
independent anharmonic treatment of the remaining modes.

Initial construction and sampling took 329.48 s, including 120.35 s to save
the connected Hamiltonian and 206.96 s more for the eigenwindow. Reusing that
matrix/spectrum, the independent 2048-sample refinement took 37.59 s. A repeat
invocation verifies model/source identity, preserves the initial result, and
reuses the saved spectrum instead of reacquiring the joint field.

### TD on the connected model

The same connected Hamiltonian can be used in TD. It is not propagated as a
product of independent core and added-block propagators when their mutual
interaction is retained. Existing Gaussian bath tools retain correlations of
the initial source with the harmonic spectators.

`vibronic_td_rates.prepared_spectator_filtered_rate` now adapts fixed
conditional doorways to the existing positive Gaussian filter accumulation
kernel and diagonal `QuantumDynamics`. The electronic coupling is already in
the supplied source. Both signs of time are integrated before squaring the
amplitude. Fine/coarse/short temporal controls share the same finite projected
sources and retain the supplied spectator weights without renormalization.
This adapter reuses a prepared spectrum; it is not an implementation of a new
matrix-free all-mode propagator.

For the connected five-mode zero-spectator doorway, TI and positive TD both
give 1507.27181051948 s^-1. Differences at 0.25/0.5 fs and 2497/1872.75 fs are
below 3e-12 s^-1; the check took 4.08 s. This is one conditional contribution,
not an independent TD estimate of the total five-mode rate. Linear correlation
Fourier checks and their numerical controls remain archived on Oracle; the
qualified comparison uses the existing positive filter to avoid subtractive
cancellation. The standalone molecular validation and 34 passing Oracle
regression tests are recorded in `docs/reports/vibronic_joint_block_20261025`.

Represent residual potential couplings by their matrix elements in the coupled-core/1D/harmonic product basis. Treat genuinely weak, nonresonant terms through first and second order. In a centered but asymmetric anharmonic 1D potential, the mean coordinate can be nonzero, so first-order diagonal contributions must be evaluated rather than assumed to vanish.

Use existing `matrix_trinity.local_quadratic` for external quadratic self-energies and explicitly diagonalized resonant polyads. Its input deperturbed energies must exclude the contributions that this engine adds. Retain the operator/state corrections required for transition amplitudes, not just energy corrections. Near-degenerate denominators require a selected variational block, even when the bare coupling is small. Couplings already retained inside C are excluded from the external perturbation.

The common curvilinear kinetic owner supplies the metric and its kinetic couplings consistently. Existing `native_active_bath` chart and `curvilinear_vpt2` tools are the relevant owners; a potential-only perturbation does not certify a complete internal-coordinate Hamiltonian. Higher-order interblock potential terms omitted by the three-tier model remain an explicit model approximation and require observable checks.

## Existing and newly qualified components

- `native_pes_hamiltonian.build_native_modal_hamiltonian`: unchanged potential projection and finite active Hamiltonians.
- `vibronic_independent_modes.solve_independent_native_modes`: repeated 1D slices, reusing that projector, with energies and HO wavefunction expansions retained. The current solver uses a constant diagonal Cartesian-modal kinetic reference. It is not, by itself, a variable-metric internal-coordinate solver.
- `vibronic_independent_modes.harmonic_mode_states`: exact harmonic members of the same ladder interface.
- `vibronic_independent_modes.independent_mode_energies`: one absolute energy convention including each mode's ground energy once; no implicit ladder extrapolation.
- `vibronic_independent_modes.EnergyCorrectedSpectatorObservable`: explicit preliminary energy-only correction over the existing coupled source. Its paired reference and corrected evaluations reuse conditional packets. It preserves harmonic overlap labels and does not claim to include anharmonic 1D wavefunction corrections.
- Existing SENTINEL importance, residual importance and paired-difference samplers: finite-domain rate sums and controlled comparisons.
- Existing native active/bath charts, curvilinear metric tools and local quadratic/polyad tools: ingredients for the common-coordinate extension.

### Common orthonormal representation adapter

`vibronic_common_basis.CommonCoordinateBlock` now contracts coupled, diagonal
and harmonic states expanded in the same identified orthonormal reference.
Both states must have the same reference frequencies and measure. The API
does not turn separately computed normal-mode expansions into common states.
`common_product_overlaps` evaluates selected product overlaps without building
the full product basis.

`factorized_common_coordinate_rate` evaluates a fixed initial product state
with constant electronic coupling and a Gaussian line profile. It reuses
`matrix_rovib.statistical_convolution.convolve_discrete_measure` with
`positive_direct`, retaining the full supplied 1D wavefunctions. Electronic
gap means final minus initial reference energy; absolute block energies
include ZPE once. No probability renormalization is applied after truncation.
Linear deposition displaces a line by at most one grid step per block;
Gaussian envelopes bound this transport error. Positive high-energy
truncation has a separate bound. These bounds concern the supplied finite
block spectra, excluding roundoff, omitted eigenstates and model error.

`selected_quadratic_dressing` adds external quadratic wavefunction terms
through second order around the exact polyads owned by `local_quadratic`.
`quadratic_overlap_orders` contracts the corresponding amplitude orders on
both electronic states. Induced second-order resonances are rejected for
explicit polyad enlargement. This interface does not yet add these amplitude
orders to the factorized FGR convolution.

Oracle qualification: 20 tests passed in 1.27 s, covering finite exact FGR
enumeration and grid-error envelopes, complex phases and reordered reference
rows, external wavefunction normalization through second order, cubic residual
scaling against direct diagonalization, resonant polyads, induced resonances,
and a 27-mode separable model checked against a binomial sum. The latter is
an algorithmic example, not a molecular convergence result. Existing local
quadratic and independent-mode tests were included.

The shared convolution module was already present in the local working tree
but was untracked at qualification time; it was copied unchanged to the
isolated Oracle runtime. It is a required shared dependency, not a new kernel
introduced here. Its integration history must be preserved by its owning work.

The full common-internal-coordinate molecular adapter, including consistent
metric/kinetic projection and the connection of residual-coupling amplitude
orders to the rate, remains incomplete. No new common-coordinate molecular
rate is claimed. The previously prepared separate-frame 1D spectra cannot be
substituted directly into this common-reference API.

## Qualification sequence

### Current separate-frame diagonal-energy extension

The effective diagonal option is an explicit spectral operator
`H_s = H_s,C + sum_j epsilon_s,j(N_s,j)`: each 1D native slice supplies its
eigenenergy ladder, while the number-state wavefunctions used in the existing
Duschinsky source remain harmonic. The initial spectator energy shift is
supplied once as `sum_j [epsilon_i,j(0)-omega_i,j/2]`. This is not a full
anharmonic-1D wavefunction overlap calculation and does not complete the
common-coordinate extension reserved for subsequent work.

`vibronic_contracted_rates.ContractedSpectatorObservable` reuses the existing
Gaussian component contraction, `ContractedModeProduct`, and prepared spectral
window for a general coupled core/group source. Complex phases are retained.
Its immutable last-batch packet cache allows multiple diagonal-energy models
to use the same conditional source. `EnergyCorrectedSpectatorObservable` accepts
this provider as well as the existing sparse provider. `qualify_independent_ladders`
compares 1D energies and phase-invariant wavefunction fidelities in identified
HO references, returning qualified occupation prefixes without extrapolation.

Use the existing Gaussian number moments to bound any unqualified spectator
sector independently of its diagonal energies, with the maximum positive
Gaussian line profile as the rate envelope. Such bounds refer to the supplied
Gaussian generator and exclude floating-point interval enclosure. Freeze known
occupation support and proposal parameters before independent residual sampling.
The exact known sum and the complementary estimate use the complete normalized
proposal; known draws have zero residual, with no rejection/resampling.
Selected positive-filter TI/TD checks must use identical conditional sources
and target energies for each specified energy model. They are not total-rate
TD estimates. Molecular evidence is archived in
`docs/reports/vibronic_diagonal_spectators_20261025/`.

For the connected molecular block, separate three finite-representation
controls: retained added-block eigenlevels, the core-times-block reference
energy ceiling, and the underlying HO/quadrature representation. Test each
change with identical spectator occupation draws. A small cumulative change
does not replace the separate comparisons, since basis changes can cancel.
After enlarging the retained group, recheck the energy ceiling at that group
size. Exhausting a small raw HO basis is not convergence of the native block.

`control_joint_native_block.py` reuses the saved native residual and builds
nested contracted products. `control_joint_native_representation.py` contracts
each raw representation's own eigenvectors from a common HO doorway; its
`--energy-controls` replay selects principal energy subspaces of an already
saved identical matrix. These are molecular fixtures around the general
tools, not separate production solvers. Compare existing dense drivers under
the declared resource limits before selecting a backend. Driver benchmarks
and end-to-end workflow timings must be reported separately. The current
Oracle comparisons and unresolved controls are recorded in
`docs/reports/vibronic_joint_convergence_20261025/README.md`.

1. Reproduce the existing harmonic and fixed coupled-core limits in the same chart and energy convention.
2. Converge 1D energies and wavefunctions against basis/quadrature or metric-aware grid changes.
3. Compare energy-only and full 1D overlap treatments on identical selected modes and sampling nodes.
4. Qualify residual quadratic/kinetic perturbation on small directly diagonalized subproblems, including resonances.
5. Promote a mode from H to D, or D to C, using paired changes in the target rate and their uncertainty. Determine the partition from physical effects rather than a small coefficient alone.
6. Report basis, metric/model, sampling and omitted-mode errors separately. Qualification of the current three-mode application is a reference, not a full-molecule certificate.

All heavy numerical work runs on Oracle within the authorized 128 GiB process limit. Dense points are evaluations of the frozen analytic potential; this protocol does not authorize additional electronic points.
