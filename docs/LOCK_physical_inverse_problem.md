# Physical inverse problems and persistent LAM workspaces

These interfaces reuse the production Fourier/DVR solver, state tracking,
SMITH GIC/Eckart charts and the MORPHEUS More–Hebden numerical kernel. No
molecular name controls an implementation branch.

## 1. Resume numerical work

Native and global fit request options accept:

```json
{"workspace_checkpoint_path": "fit.workspace.npz"}
```

For the next run, add `"resume_workspace": "fit.workspace.npz"`. Keep the
same physical request and numerical space. Run budgets/output paths may
change. Parameter initials are superseded by the accepted saved values.
The existing parameter JSON checkpoint remains available independently.

The atomic NPZ contains typed JSON metadata, numerical arrays, contracted
bases/operator workspaces, reference eigenstates, K-dependent subspaces and
optimizer state. The global fit additionally retains response preconditioner
inputs and warm vectors. Only action closures are reconstructed. Array
checksums and a hash of the scientific contract reject incompatible or
corrupted files. Loading never invokes pickle. Storage is uncompressed to
avoid compression cost for repeated accepted-state saves; budget disk space
for the retained eigenvectors.

## 2. Interacting bands

```python
from matrix_rovib import lam_effective_manifold
model = lam_effective_manifold(surface, native_request,
                               active_states=[0, 1], include_gap_MHz=0.01)
energies = __import__('numpy').linalg.eigvalsh(model.hamiltonian(J=2))
record = model.to_dict()
```

The record holds complex H0, linear and ordered quadratic rotational
matrices, their sensitivities and parameter paths. Exact degenerate partners
are added automatically. A unitary `gauge` rotates all matrices consistently.
The Hermitian second-order Van Vleck reduction eliminates only external
states; there are no denominators within the active manifold. This is a
low-rotation effective model, requiring a separated external space, rather
than a replacement for a converged high-J native calculation.

A global request can export this record with
`"rotational_observables": [{"system": "isotope-a", "active_states": [0,1]}]`.
`manifold_observables` then includes the local-to-global parameter map and
global covariance. Isolated `lam_state` projections still export scalar ABC.

## 3. Direct structure–PES–spectrum fit

`cartesian_lam_surface(coordinates, xyz, tangents, masses, potential,
periodic=...)` constructs the complete internal/rotation mass metric and
its flat-measure volume scalar. Shapes are grid+(atoms,3) for geometry and
grid+(atoms,3,d) for coordinate tangents. Units are angstrom, amu, MHz and
those of the declared coordinates. Linear rotors/redundant charts are rejected.

`smith_lam_surface(chart, coordinates, gic_displacements, gic_tangents,
potential, periodic=...)` realizes an existing SMITH GIC/Eckart chart and
obtains Cartesian tangents by implicit constraint differentiation. Structural
GIC offsets and curved LAM displacements use the same chart. For isotopologues
supply `masses_amu`; do not rescale an arbitrary effective mass.

```python
from matrix_rovib import fit_structure_pes_spectra
# builder(parameters) reconstructs one physical LAM surface per dataset.
# It may call smith_lam_surface and a QC/TRINITY effective-PES producer.
request = {
    "schema": "matrix.lock.structure_pes_fit.v1",
    "datasets": [{"system": "isotope-a", "request": native_request}],
    "variables": [
        {"name": "bond_shift", "kind": "structure", "initial": 0.,
         "scale": .01, "lower": -.05, "upper": .05},
        {"name": "barrier_scale", "kind": "pes", "initial": 1.,
         "scale": .1, "lower": .5, "upper": 1.5}],
    "predicates": [{"coefficients": {"bond_shift": 1.},
                    "value": 0., "uncertainty": .02}],
    "options": {"max_nfev": 100}}
result = fit_structure_pes_spectra(builder, request)
```

Native local `variables` can be empty; all outer parameters are physical
producer inputs. Fixed local coefficient values can also be supplied.
Outer priors and linear QM predicates support full covariance matrices.
Do not also declare the same QC information as local penalties. Experimental
covariance is absolute and validation rows do not enter optimization.

Every trial rebuilds geometry, kinetic tensors and PES consistently. A producer
with `derivatives(parameters)` uses exact Cartesian/mass-metric/volume-scalar
chain rules, the resident sparse ARCHITECT/ZAFF B-prime kernels, and analytic
moving LAM/K-subspace response. Product rules cover the higher native fields,
pi-squared couplings, general ordered operator words and native blend weights.
Only the required observed roots enter the frequency response. One discarded-
LAM solve is shared across parameters at a physical point; frequency and
Jacobian caches retain only one full eigensystem workspace. Independent
complete-model differences check the final derivative.

Plain callable producers retain the bounded three-point path. Automatic mode
uses the declared SMITH derivative capabilities; unsupported analytic families
use the reported numerical path. Explicit `options.jacobian="analytic"` requires
the analytic capability. A singular chart or cut degenerate LAM manifold is
rejected. The derivative check does not replace grid, chart-domain or basis
qualification. Producers must be deterministic and use fixed, nonsingular
coordinate domains.

`build_physical_lam_producer(specification)` removes the per-molecule Python
callback. `matrix.lock.physical_producer.v1` contains systems with serialized
SMITH GIC definitions, masses, coordinate grids and a potential representation.
Use `lam_gic_identifiers` and `structure_gic_offsets` for symbolic SMITH GIC
identifiers/names; explicit maps remain available for mixed coordinates.
Supported potentials are periodic/polynomial terms, QC tensor grids, and native
TRINITY dimensionless QFF artifacts. The QFF reference geometry and normal-coordinate
reference masses accompany the artifact (`trinity_qff_potential(...,
masses_amu=...)`). These reference masses/frame remain fixed when kinetic
isotope masses change; `chart_masses_amu` records this distinction. Normal-coordinate projection uses the
actual mass metric, repeated-index factorials and a fixed chart-to-QFF frame
alignment. Each representation has one reusable adapter.

A fit request can contain this specification or its JSON path as `producer`.
Run `matrix lock fit-global request.json --out fit.json`. Referenced GIC/QFF
paths resolve against their owning input file. Install optional chart/QC
adapters with `matrix-rovib[physical]`. A serialized producer, refined grids
and the accepted parameter registry remain available for a reproducible restart.

## 4. Correlated residual diagnostics

`structured_model_discrepancy(features, residuals, known_covariance,
prediction_features, lengthscales=..., calibration_indices=...,
validation_indices=...)` calibrates a Gaussian-kernel amplitude using only the
calibration rows. Features can encode J, K and LAM state; groups can identify
isotopes or other physical classes. Declare length scales before final
validation. Optional block labels reject overlap between calibration and
final-validation blocks. The conditional diagnostic reports mean model error,
uncertainty and final-validation coverage without changing physical frequencies.
It excludes kernel-hyperparameter uncertainty.

A global native request accepts `structured_discrepancy` with `features`,
`lengthscales`, `calibration_indices` and `validation_indices` in the original
observation ordering. **Both subsets must have role `validation` in the
physical fit**, must be disjoint, and calibration requires at least three rows.
Experimental, parameter and training/holdout cross covariance are retained.
The result includes the original row identities.

`cross_validate_lam_blocks(systems, request, block_keys)` independently refits
each whole physical block split, always starting from declared QM values.
The original final holdout remains excluded. It never warm-starts from the
full-data result. This can require several real fits; use purposeful blocks.

## 5. Choose useful QC calculations

`periodic_pes_qc_candidates(...)` constructs relative-energy and LAM-gradient
sensitivity rows from native potential paths, including potential-only
manifest terms. Pure kinetic/rotation parameters have zero direct QC energy
sensitivity. `geometry_builder(q)` can attach a SMITH geometry. Jobs default
to `gdv`; none are submitted. Coordinate gradients mean Cartesian QC gradients
projected on the actual chart tangents.

`select_qc_candidates(C, Jnu, candidates, batch_size=..., noise_covariance=...)`
selects the largest expected reduction in weighted spectroscopic variance per
cost. Each candidate supplies `id`, `design`, `noise_covariance`, optional
`cost` and job metadata. Full cross-candidate noise is supported; supply it
when reference energies are uncertain and shared. Otherwise candidate noise
blocks are assumed independent. Selection accounts for previously selected
points and has deterministic ties. The returned jobs must actually be computed
and incorporated before a PES changes.

A global native request accepts `qc_acquisition` with `candidates`, optional
`target_rows`, `observable_sigmas`, `batch_size`, and full `noise_covariance`.
The native line Jacobian and fitted covariance are used directly. This is a
linearized information forecast, not an accuracy guarantee.

## Evidence and limits

The accompanying qualification report records the exact regression command
and source identities. Fifteen dedicated tests cover all five interfaces,
with 344 passing checks in the combined regression including one existing
SMITH chart check. These establish numerical correctness on the stated
problems; they add no new experimental molecular benchmark or QC job.

## Coordinated precision control

`qualify_lam_accuracy(surface, native_request, policy, grid_builder=...)`
allocates a common frequency budget over grid, Fourier cutoffs, LAM states,
K contraction, roots and response states. It checks both the L1 sum of
independent refinement changes and simultaneous enlargement. The default
budget is 0.01 of each experimental sigma. Refinement differences are convergence
estimators, not rigorous bounds or QC error bars. Exhausting a necessary
refinement budget prevents certification.

A structural fit enables the same controller with:

```json
{"options": {"numerical_accuracy": {
  "fraction_of_experimental_sigma": 0.01,
  "maximum_grid_sizes": [33], "maximum_fit_passes": 3
}}}
```

Physical producers reconstruct the chart, metric and geometric scalar on each
new grid. The controller refits from the last accepted physical parameters,
retains tracked assignments, and returns the qualified/restart request. It
never resets the fit to the original QM values during numerical refinement.

## Nonlinear uncertainties

```json
{"options": {"nonlinear_uncertainty": {
  "profile_parameters": ["barrier_scale"],
  "parametric_samples": 100, "seed": 1729,
  "block_keys": ["band-a", "band-a", "band-b", "band-b"]
}}}
```

Supply one block key per observation, including withheld rows. The actual
native model is reoptimized at each profile point and for each correlated
parametric spectrum. Validation rows remain excluded. The report includes
asymmetric profile intervals only when bracketed, parameter percentiles,
nonlinear physical prediction intervals, convergence failures and the seed.
It reports experimental and augmented ranks separately.

Whole-block jackknife refits preserve the correct retained covariance marginal,
including correlations across blocks. `block_bootstrap_samples` additionally
resamples entire blocks when those blocks are statistically independent;
correlated blocks require jackknife and correlated parametric refits. Priors
are fixed, so these are conditional uncertainty estimates. A small replicate
count in the qualification example checks the implementation only; it does
not establish calibrated experimental coverage.

## Complete GDV/QC cycle

1. Produce candidate geometries and analytic Cartesian tangents with
   `producer.qc_geometry(system, coordinate, parameters)`. Pass this as the
   geometry callback to `periodic_pes_qc_candidates`, then select the batch.
2. Prepare `matrix.lock.qc_cycle_request.v1` containing `candidates`,
   `selected_ids`, `atoms`, explicit `route`, `reference`,
   `qm_prior_values`, `qm_prior_covariance`, and `producer_specification`.
   The reference contains its coordinate and geometry. The potential component
   being updated must explicitly declare `energy_kind: "electronic"`;
   bath/ZPE corrections remain separate from electronic QC observations.
3. Use the commands below to prepare, import and refine.

```sh
matrix lock qc-cycle prepare qc-request.json --directory qc-round-01
# The ledger contains each gdv input and formchk command; run them explicitly.
matrix lock qc-cycle collect qc-round-01/cycle.json
matrix lock qc-cycle refine qc-round-01/cycle.json --out refined-qm-pes.json
```

Preparation and collection are resumable and content-bound. Missing registered
inputs can be restored; changed inputs or physical contracts are rejected.
Collection requires normal GDV termination plus FCHK energy/gradient data,
checks atom order and frozen geometry, aligns Cartesian frames, and projects
physical gradients with the SMITH tangents. It checks log/FCHK energy agreement
and retains source hashes. Partial collections remain incomplete.

`reference_energy_sigma_MHz` adds the shared reference-energy covariance;
`noise_covariance` accepts a full candidate covariance. The PES refinement uses
**the original QM prior**, while a spectral posterior may guide acquisition.
The accepted Gaussian update is checked against reevaluation of the physical
PES, its objective and positive covariance. It stores the result-source digest
and updated QM covariance. Repeating the same refinement does not assimilate
the same QC observations twice.

`apply_qc_prior(request, refinement)` replaces the matching original QM prior
block for the next spectral fit. It replaces existing QM predicates automatically when their `source_id`
matches the original QM source. Ambiguous overlap or correlations to sources
not included in the QC update are rejected. CLI refinement also accepts
`--fit-request old.json --request-out updated.json` for this replacement.
This preserves the distinction between new QC information and already used
experimental frequencies.

The executable example is
`examples/lock/physical_inverse_problem/qualify.py`; it generates the numerical
workflow report with `--out report.json`. Its GDV/FCHK records are synthetic:
no electronic job or new experimental benchmark is implied.

### Kinetic boundary consistency

Dense assembly, iterative actions and kinetic coefficient derivatives now use
the same production dispatcher for periodic, confined and mixed boundaries.
In particular the fully confined multidimensional dense branch now uses the
positive full-metric flux form already used by the iterative branch. Existing
results obtained with that earlier dense discretization must be numerically
requalified before reuse. This changes neither electronic input data nor
experimental assignments. The executable qualification compares these three
boundary forms directly and records the errors.

The independent derivative check can enlarge an unresolved numerical reference
step automatically, one parameter at a time. It requires consistency of
successive differences and agreement with the analytic derivative; fit
parameters remain fixed during this check. The selected step multipliers are
recorded. This avoids treating subtraction noise at a large torsional energy
offset as a physical derivative mismatch.

The kinetic convention is versioned as
`matrix.lock.primitive_kinetic_flux.v2` and enters workspace contract hashes.
Workspaces created under the previous numerical convention are rejected;
accepted parameter values can still seed a fresh numerical workspace.

Structural results include a complete `restart_request`: accepted values,
optimizer radius/damping, parameter registry and the native level selectors
remapped to the accepted eigensystems. Numerical refinement retains its
policy in that request. Restarting therefore preserves assignments as well
as parameter values, including after changes in level ordering.

## 11. Projector continuation near crossings

Structural fits now transport quasi-degenerate spectral spans from the last
accepted point. Rejected trials cannot update the reference. Eigenvectors
are kept as eigenvectors for frequency and intensity calculations; polar
rotations are diagnostic transported bases with their generally non-diagonal
Hamiltonian. Molecular irreps and invariant translation sectors restrict
matching before projector scores are evaluated.

Use native dataset options:

```json
{"tracking_subspace_gap_MHz": 0.000001,
 "tracking_minimum_principal_overlap": 0.7}
```

The gap is **absolute MHz**; choose it from the energy resolution appropriate
to the calculation. Structural fits default to the displayed gap. Native
standalone fits opt in with the same option. Degenerate subspace identity
can be stable even when individual eigenvectors rotate: individual labels
inside an exact degeneracy do not thereby become observables.

`transport_spectral_subspaces(reference_energies, current_energies, cross_gram,
...)` also accepts common-channel transition fingerprints. Fingerprints
resolve assignments *within* a matched span; production structural fits do
not invent fingerprints when no common channel representation was supplied.

## 12. Supported parameter combinations and conditional refits

Structural results include scaled SVD analyses of both the experimental and
predicate-augmented whitened Jacobians. Observable/null contrasts and the
individual projection scores accompany a QR-selected representative column
set. A representative constant is not independently determined merely because
fixing another constant makes its fit possible.

```json
{"parameter_selection": {
  "mode": "refit", "source": "experimental",
  "rcond": 1e-10, "minimum_singular_value": 0,
  "verify_nonlinear": true
}}
```

These are structural **outer options**. `mode=report` is the default and
retains all variables. `source=augmented` retains directions supported by
QM information as well as experimental data. `mode=refit` optimizes the
independent representative columns and explicitly fixes the complement at
its accepted values, preserving physical box bounds. The selected registry
is saved for restart. Contrasts, scales, initial/final ranks and fixed values
are reported, as is the conditional covariance. The unrestricted covariance
is separately labeled; null directions are not finite-uncertainty estimates.

`verify_nonlinear=true` actually refits the full physical model and compares
experimental/augmented chi squares and independent validation residuals.
It does not silently choose a model using the validation rows. A conditional
refit needs an explicitly reduced uncertainty request before resampling;
the full-parameter uncertainty routine is rejected in that mode.

The public `select_spectral_parameters` accepts any already whitened
experimental/augmented Jacobians, irrespective of the molecule or solver.
Scales define physical increments and therefore must be declared.

## 13. Higher-order Hermitian operator reduction

```python
from matrix_rovib import lam_ordered_effective_hamiltonian
model = lam_ordered_effective_hamiltonian(
    surface, native_request, active_states=[0, 1], maximum_order=4,
    include_gap_MHz=0.01, memory_budget_bytes=512*1024**2)
H = model.hamiltonian(J=2)
record = model.to_dict()
```

`downfold_ordered_operators` is the general matrix/operator API. Its input
terms contain `rotation_word`, complex `matrix_MHz`, and a `source` label;
rotation-independent terms belong in `h0`. The production adapter reuses
native Fourier/DVR contraction, Watson algebra, pi-squared couplings, and
the declarative ordered momentum/rotation manifest. Spin-space downfolding
requires explicit spin tensor operators and is currently rejected by this
LAM adapter rather than silently omitted.

The Bloch wave operator is solved recursively with active/external
Sylvester denominators, followed by canonical orthonormalization with
`(I + chi† chi)^(-1/2)`. Angular words are noncommuting and remain ordered.
All degenerate active partners are included. Rotation-independent energy
origins are removed during the recursion to reduce cancellation. Terms and
memory estimates have explicit limits; excessive expansions fail rather
than silently dropping terms.

Order means homogeneous angular-word degree. The default is four; higher
orders are configurable under the same coefficient budget. Coefficients
retain source-family products. At second order, each virtual external-state
contribution is also listed. Optional external-state labels can identify
independently assigned mode characters; higher-order mixed pathways must not
be interpreted as independent additive mode effects. Native factor labels
identify the linear, quadratic, distortion, momentum and manifest families.
The numerical native and symbolic Watson paths share one implementation.

A global fit can export this representation through
`rotational_observables: [{system: ..., active_states: [0,1],
maximum_rotation_order: 4}]`. This export explicitly states that coefficient
uncertainties have **not** been propagated. Increase the external LAM space
and order and compare to the full production Hamiltonian before treating a
low-rotation series as converged at the intended J. Invariance residuals
measure the formal recurrence, not experimental accuracy.

Methodological reference: [Bravyi, DiVincenzo and Loss,
Annals of Physics 326 (2011)](https://arxiv.org/abs/1105.0675).

## 14. Sequential QC campaigns

```sh
matrix lock qc-campaign campaign-input.json --directory campaign
```

The input schema is `matrix.lock.qc_campaign_request.v1`, containing:

- `fit_request`: the serialized structural/PES fit, including its producer;
- `qc_request`: the arguments of `prepare_qc_cycle` (atoms, explicit route,
  reference geometry/coordinate, **original** QM values/covariance and source,
  producer specification); candidate selection belongs to the campaign;
- `candidates`: frozen geometries, SMITH tangents, energy/gradient noise,
  IDs and optional costs; their design matrices are recomputed from the PES;
- optional `noise_covariance`: joint candidate observation noise before the
  shared reference-energy contribution;
- `acquisition`: `batch_size`, `minimum_gain`, optional `target_rows`,
  `observable_sigmas`, `maximum_rounds`, `target_maximum_sigma_MHz`.

Each invocation imports completed GDV/FCHK outputs, updates the original QM
prior using **all distinct acquired data**, refits the native spectrum from
the accepted checkpoint, and prepares the next batch. It returns
`awaiting_QC` while results are missing; it never launches GDV. Already
collected output files are reused by verified content hashes in cumulative
rounds. The immutable original prior and cumulative update avoid counting
past QC or spectral information twice. Original overlapping predicates must
carry the matching source ID.

Selection retains the induced correlation between parameters and future QC
noise, including a common reference energy, after previous QC and the local
Gaussian spectral update. Simply treating new noise as independent of the
spectral posterior would be incorrect. `conditional_qc_noise` and the new
`parameter_observation_cross_covariance` argument of `select_qc_candidates`
expose this operation independently.

The campaign requires identifiable full-parameter covariance and fixed-
geometry **PES coefficients** for its QC update; structural-geometry QC
updates are not inferred from electronic gradients. Bound-active or singular
posteriors cannot support an unconstrained Gaussian acquisition claim. The
stopping target concerns parameter-propagated frequency uncertainty, not
PES model error or experimental predictive accuracy. Independent validation
rows remain outside the fit. An exclusive file lock and registered rounds
protect resumability and prevent concurrent mutation of the same campaign.

## 15. Coordinated task execution

Structural outer options accept:

```json
{"execution_budget": {"workers": 4,
 "memory_budget_bytes": 2147483648,
 "shared_resident_bytes": 268435456,
 "cache_budget_bytes": 134217728}}
```

Independent systems run in deterministic largest-cost-first waves. The
planner reserves all retained outputs plus shared/cache memory before
admitting temporary workspaces. BLAS and inner native worker counts are one
under the outer executor. The saved execution report records each wave and
its estimated memory. This is declared memory accounting, not an OS hard
limit; shared producer/chart storage must be included in the shared budget.

`LOCKResourceExecutor` and `LOCKTask` also schedule independent symmetry
blocks or any independent statistical tasks. `map_lock_refits` gives each
serialized isotopologue/resampling request its own producer and optimizer;
no mutable fit context is shared between concurrent refits. Output order is
the original request order. `cached_arrays` offers a bounded immutable
factorization/assembly cache keyed by the complete supplied physical
contract. Incompatible contracts never reuse cached arrays. Nested submission
to the same executor is rejected instead of oversubscribing or deadlocking.

### Qualification status of these extensions

The October 19 numerical regression passes **374 tests**, including 30 new
cases for these extensions. Coverage includes arbitrary rotations of
near-degenerate spans and incomplete boundaries, parameter-unit invariance,
conditional native refits and restart, serial/parallel parity, analytic
second/fourth-order limits, agreement with the existing manifold reduction,
external-state elimination, both Watson reductions and all implemented
native polynomial families, resource-budget failures and task draining, and
conditional QC covariances against direct joint-Gaussian conditioning.

A two-round **synthetic** GDV/FCHK campaign exercises real SMITH coordinates,
QC import, cumulative QM updates, file reuse, native spectral refits and
checkpoint restart without launching an electronic-structure executable.
The existing physical inverse-workflow qualification also passes on the new
source. QC coefficient designs now use analytic PES terms directly, avoiding
unit-increment cancellation against large parameter values. The opt-out
tracking diagnostic retains its previous public format.

The numerical report and source hashes are frozen in
`docs/reports/lock_methodological_extensions_regression_20261019.json`.
These results qualify the exercised numerical implementations; they do not
establish new molecular predictive accuracy, a production speedup, calibrated
coverage, or uniform convergence of high-order reductions at high J.
The preceding static-only audit is a historical record, superseded for this
source by the numerical report.

The full static lint audit also detects 17 pre-existing undefined-name
findings in the legacy single-system adapter in `lam_global_fit.py`.
The new ordered-observable export introduces no additional lint findings;
the unrelated legacy adapter branches have not been changed by this work.

## Frozen numerical and predictive acceptance gates (2026-10-19)

`converge_lam_basis` accepts a scalar or per-observation
`frequency_budget_MHz`. Independent grid, LAM, and response checks share a
conservative sum-of-absolute-changes budget. Jacobian changes are measured
per declared parameter scale. No cancellation between axes certifies a result.
Limits `maximum_lam_states`, `maximum_response_states`, `maximum_grid_sizes`,
and `maximum_rounds` bound the work. Exhausting a limit is an incomplete
qualification, not convergence. Symmetry-completed retained dimensions are
used when choosing the next LAM count: two requests yielding the same span
are not independent convergence evidence. Grid refinement preserves exact
translation orders and Nyquist parity. Refinement interpolates the represented
fields; it supplies no additional QC information.

```python
qualified = converge_lam_basis(surface, request, {
    "axes": ["grid", "lam_states", "response_states"],
    "frequency_budget_MHz": [0.01 * row["uncertainty_MHz"]
                             for row in request["observations"]],
    "maximum_lam_states": 180,
    "maximum_grid_sizes": [42, 42],
    "maximum_rounds": 8,
})
# A false `converged` value must remain visible in downstream interpretation.
```

The model-independent functions in `matrix_rovib.closure_diagnostics` separate:

- bounded statistical stationarity from experimental and augmented rank;
- distances from physical bounds in declared parameter scales;
- training and held-out residual families;
- continuity of the retained LAM span, invariant to rotations within it.

A small trust radius does not certify convergence. If an infinitesimal
parameter step replaces a retained direction by an excluded one, the chosen
truncation is not a smooth local inverse problem. Increase and qualify the
space before interpreting its derivatives or adding physical operators.
`retained_space_continuity` is an audit gate, not a replacement for the
production assignment tracker. Diagnostic summaries assume already whitened
residuals/Jacobians; correlated experimental and QM blocks must be whitened
before calling them. Residual family RMS values are descriptive and do not
constitute a correlated hypothesis test.

Exact invariant translation sectors are now assembled and diagonalized also
when the *complete* spectrum is requested. The existing full molecular
symmetry path retains precedence for complete spectra with an explicitly
supplied additional action; no Abelian replacement of that action is made.
All sector eigenpairs are embedded into the original product basis. Energy
indices inside degeneracies remain representation-dependent; physical
continuation must use the saved assignments and projectors.

Reproduce the bounded closure diagnostics (BLAS threads set to one):

```sh
python examples/lock/close_physical_methods.py diagnosis --out diagnosis.json
python examples/lock/close_physical_methods.py precision --out precision.json
python examples/lock/close_physical_methods.py profile --workers 1 --out serial.json
python examples/lock/close_physical_methods.py profile --workers 4 --out parallel.json
python examples/lock/verify_frozen_installation.py --out installation.json
```

The installation check builds the four LOCK core packages in isolated source
copies, compiles both required C++ extensions automatically, installs all
runtime dependencies in a fresh virtual environment, checks their consistency,
and replays the reference spectrum. Its runtime tests exercise the installed
packages without checkout imports. The suite dispatcher `matrix-cli` has its
own suite-wide dependency set and remains covered by the checkout regression;
it is not claimed to be installed by the core-only test.

### Fixed Galerkin fitting and acetone qualification

`options.lam_contraction="fixed"` keeps one variational LAM span during the
inner fit. Potential and kinetic parameters remain adjustable: the complete
current J=0 Hamiltonian is reprojected, including off-diagonal terms. Its basis
response is zero for that fixed span. Only accepted parameter points promote
the continuation reference. After fitting, rebuild and enlarge the span before
interpreting numerical accuracy. Constant kinetic/rho fields admit an exact
polynomial response using shared projected momenta; nonconstant fields retain
the general product-rule implementation.

The corrected acetone example distinguishes two verified outcomes:

- the complete native effective ERHAM fit reproduces the reference standard
  deviation, 2.41727712 versus 2.4172771, for 671 components / 621 features;
- the explicit coupled QM potential with mean kinetic coefficients gives
  4.63862 / 4.42313 MHz training/validation RMS, with a numerical error ladder
  below 10 Hz. Physical incompleteness is not numerical nonconvergence.

The source-derived offline fixture and `verify_erham_reference.py` make the
first comparison independent of network access and an external executable.
The current `acetone_qm_blind/run.py` defaults to the corrected excited-state
physical model; the historical barrier-only replay is explicit and superseded.

### Second-host qualification (mac-studio, Python 3.12)

The second host exposed a packaging ABI mismatch: the former Python 3.12 build
used NumPy 1.26 headers while dependency resolution installed NumPy 2.3. Build
headers are now pinned to NumPy 2.1.3 on every supported Python. The same C++
wheels pass 59 installed-core tests in each of independent NumPy 2.3 and 1.26
environments. The full checkout regression passes 415 tests on both hosts.

The complete native acetone fit reproduces the reference standard deviation
on mac-studio. A portable replay of the accepted QM checkpoint, without refitting
or reassignment, changes the frequencies by at most 0.032 Hz. All four workspace
files match their recorded SHA-256 hashes after transfer. Detailed host,
source, wheel, dependency, command, and numerical records are in
`docs/reports/lock_mac_studio_qualification_20261019.json` and its companion
reports. This does not constitute a Linux or GitHub Actions qualification.
