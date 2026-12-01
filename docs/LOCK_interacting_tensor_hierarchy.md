# Interacting states, explicit spin spaces and a joint physical hierarchy

These interfaces extend the development code after `lock-jcp-freeze-20261019`.
They do not change the frozen release or its molecular qualification claims.

## TRINITY to LOCK

`build_lock_contracted_model` preserves the diabatic GVPT2 Fermi/DD blocks.
It also accepts three complex Hermitian `coriolis_matrices_cm`, the coefficients
of body-fixed `Ja,Jb,Jc` in the same vibrational basis and axis frame. Upper
off-diagonal blocks are ordered products; lower blocks are their adjoints.
The JSON model now records `rotation_word` and `imaginary_MHz`; old inputs
retain their scalar real interpretation.

Alternatively, supplying `diabatic_rotational_constants_cm` automatically
contracts the linear mixed metric in `rovibrational.metric_first_cm` through
`matrix_trinity.contract_modal_coriolis`. It uses the TRINITY convention
`T = P.G.P/2`, dimensionless oscillator coordinates, and analytic matrix
elements of `{p_i,q_j}/2` before projection. No truncated q/p matrix products
are used. Higher mixed metric derivatives require their own contracted
coefficients; they are not inferred from a linear derivative.

Explicit Coriolis requires deperturbed rotational constants: adding it to
effective alpha constants would double count its perturbative contribution.
The producer remains responsible for that deperturbation and for a complete
symmetry basis, including all partners of non-Abelian irreducible spaces.

```python
from matrix_rovib import build_lock_contracted_model, solve_contracted_rovib

model = build_lock_contracted_model(
    gvpt2, rovibrational,
    diabatic_rotational_constants_cm=diabatic_rotors,
    target_states=[0], j_values=range(21),
)
spectrum = solve_contracted_rovib(model, j_values=range(21))
```

`retain_contracted_manifold` takes the transitive closure of nonzero couplings
over the declared J range. It removes only disconnected components, avoiding
gap heuristics and small denominators. This is conservative and exact within
the supplied state basis; it does not certify completeness outside that basis.

## Ordered reduction with explicit spin spaces

`downfold_tensor_operator_model(model, rotation_words, active_states, ...)`
consumes a production `CompiledOperatorModel` whose named internal spaces
contain LAM, electron spin and each nuclear spin. `rotation_words` maps term
labels to ordered Cartesian angular words (axes 0,1,2). Unmapped terms enter
the complete rotation-independent H0. Parameters and adjoint conventions
match the operator engine.

Spin-only interactions therefore enter the reference eigenstates and energy
denominators exactly. The existing canonical Hermitian reduction generates
mixed spin/LAM/rotation coefficients with source provenance. It retains the
spin spaces explicitly, closes declared near degeneracies, and enforces term
and memory budgets. Its reference eigenvectors and space registry are exported
with the coefficients. Active indices denote H0 eigenstates, not bare LAM
indices; include every partner required by symmetry.

For the production Fourier/DVR basis, pass
`spin_operator_builder(surface, basis)` to
`lam_ordered_effective_hamiltonian`. The builder returns `(model, words)`
containing **spin corrections only**, on that exact LAM basis as its first
named space. Native spin-free operators are then lifted onto the spin
identities. Angular factors must come from the physical angular tensor
producer; this interface does not reinterpret arbitrary body-fixed Cartesian
spin products as the native Wigner-coupled Hamiltonian.

### Automatic native spin route

Supplying `spin_model` and doubled `two_F` now selects the native angular
producer directly; **no external tensor builder is needed**:

```python
from matrix_rovib import lam_ordered_effective_hamiltonian

effective = lam_ordered_effective_hamiltonian(
    surface, {'lam_states': 12}, spin_model=spin_model, two_F=3,
    active_states=[0], maximum_order=4, include_gap_MHz=1.0,
)
energies = __import__('numpy').linalg.eigvalsh(effective.hamiltonian())
```

All N allowed by F, S and all nuclear coupling paths are inferred from
triangle/parity rules. `active_states` denotes retained LAM parents; every
spin coupling path of their native rotational levels is included. The
producer shares its basis and operator assembly with
`solve_spin_hyperfine_lam_rotation`, including spin-rotation anisotropy, ZFS,
spin–LAM momentum, quadrupole, Fermi contact, electron–nuclear dipolar,
nuclear spin-rotation and nuclear pair couplings, as constants or supported
coordinate-dependent fields. Consequently the native Wigner phases and
N-changing rank-1/rank-2 matrix elements are retained.

For a previously solved LAM basis, `build_native_lam_spin_operator` exposes
the same physical matrix; `native_spin_effective_hamiltonian` reduces it with
an explicit N-to-native-level selection. That lower-level interface uses the
supplied N range; the high-level route above closes it automatically.

The automatic expansion is at **fixed F in the coupling between retained
and external manifolds**, rather than a polynomial in J. Complete PHP and
QHQ, including their spin interactions, are kept exactly in H0. The canonical
Hermitian reduction expands only their mutual coupling. This distinction is
necessary because anisotropic native spin tensors connect different N.
Near-degenerate H0 states are retained before division. `embedding()` returns
the isometric approximate wave operator in the original coupled-F basis;
the JSON report preserves the spin model, reference vectors and coupling
orders. Memory limits are checked before dense contraction and N closure.

The result is a finite-order effective expansion. Agreement with the full
Hamiltonian and convergence in order/external space remain qualification
requirements, even when algebraic invariance residuals are small.

## One selection budget for physical blocks

`NModeCouplingBlock` can now include `field_increments` alongside active and
contracted n-mode pairs. An atomic block may contain any combination of:

- `potential_MHz`, `geometric_potential_MHz`;
- `quadratic_kinetic_MHz`, the complete reference-frame quadratic form in
  `(p,J)`, with mixed blocks `-F rho.T` and rotational block `R+rho F rho.T`;
- `dipole_au` and existing `spin_tensor_surfaces_MHz.<key>` fields.

Increments are finite real arrays on the existing grid, in its coordinate
units and frame. Complete symmetry orbits belong in the same block. Dipole
and spin increments require declared reference fields (which may be zero).
They are already contracted physical fields; transverse tensor expansions
still use the existing common-state VSCF contraction in the specification.
All selected kinetic increments are summed before Schur reconstruction;
nonpositive forms are rejected. Direct independent increments to F/rho/R
are deliberately unsupported.

```python
from matrix_rovib import NModeCouplingBlock, select_nmode_couplings

block = NModeCouplingBlock(
    'complete-physical-orbit',
    field_increments={'quadratic_kinetic_MHz': delta_Q, 'dipole_au': delta_mu},
    prerequisites=('required-base-coupling',), estimated_cost=2.0,
)
result = select_nmode_couplings(
    base_surface, fixed_request, nmode_specification, blocks,
    frequency_budget_MHz=0.01, observable_budgets={'intensity': 1e-6},
    numerical_policy={
        'maximum_vscf_quanta': 12,
        'native': {'axes': ['lam_states', 'fourier_cutoffs', 'grid']},
    },
    maximum_evaluations=16,
)
```

The deterministic selector minimizes the largest normalized observable error
against the full supplied reference, per declared added cost. Native intensity
budgets are **absolute line-strength budgets in the evaluator's units**,
not relative percentages. Any declared temperature weighting follows the
existing native evaluator. Blend budgets apply to individual component
strengths, while the frequency budget applies to the measured blend.
No experimental residuals enter selection. Reports include property changes
and budgets; exhausted evaluation budgets cannot certify a failing subset.

### Joint numerical qualification of intensities

With `numerical_policy`, the same selection call now checks both frequencies
and intensities, including independent and simultaneous native basis
enlargements and an independent transverse VSCF enlargement. No separate
manual intensity qualification is needed. `numerical_fraction` reserves part
of each observable budget for selected/reference numerical errors. Native
and VSCF absolute error estimates are summed; compression and the two model
envelopes must fit in the original budget. A strength failure, missing dipole
or exhausted representation cannot produce a positive certificate merely
because frequencies pass. Near-zero strengths use the declared absolute
budget without division by a tiny intensity.

The report includes `property_basis_convergence_certified`, per-component
numerical envelopes and combined compression/error estimates. For a single
surface, `qualify_lam_accuracy(..., {'intensity_budget': ...})` exposes the
same native independent/joint checks. Without `numerical_policy`, selection
remains a compression comparison and explicitly does not certify basis
accuracy. Qualification concerns the supplied surfaces and declared numerical
axes; it is a convergence estimate, not a rigorous bound or a claim about
missing physical terms or QM predictive accuracy.

## Effective coupled-spin observables and analytic inner fits

`native_spin_effective_dipoles` applies the same order-matched isometric
wave operators as the Hamiltonian: `W_F.conj().T @ mu_FG @ W_G`.
The inverse square root of the truncated wave-operator metric is resummed;
this does not assert that all higher coupling orders have been retained.
`native_spin_effective_spectrum` reuses production hyperfine selection rules,
strengths and population factors. A retained partition function alone does
not certify thermal completeness of omitted states.

`qualify_native_spin_reduction` assembles each native F block and diagonalizes
its full reference once. It tests increasing coupling orders, term values,
Ritz residuals and absolute strengths; exactly degenerate strengths are
projector sums. If needed, it adds a whole LAM parent and its degenerate
partners, ranked by the physical Ritz residual. Evaluation, dimension and
memory limits are explicit. The statuses distinguish a qualified reduction,
a complete space, a full-solver fallback, exhaustion and the full-reference
floating-point precision limit. Experimental residuals never guide this
selection. The full reference makes this a setup qualification, not a claim
of eliminating every full diagonalization.

`canonical_spin_response` differentiates the block Sylvester equations and
the positive metric inverse square root analytically. Internal degeneracies
are allowed; a closing external gap prevents reduced response. Discrete
P/Q selection and the native Galerkin basis remain fixed in an inner fit.
`effective_spin_dipole_response` includes both wave-operator derivatives and
the physical dipole derivative. `native_spin_parameter_matrices` obtains
linear spin/tensor directions from the native angular producer, preserving
coordinate-field override semantics. For structural, PES or basis-dependent
parameters the caller must supply complete physical H and dipole derivatives
in one common fixed basis; these are not inferred from scalar parameter names.

`NativeSpinReducedEvaluator` supplies analytic centroid-frequency and
projector-strength Jacobians. Tracking references advance only at accepted
optimizer points. A failed gap or Ritz test switches permanently to the full
represented solver; `fit_native_spin_reduced` restarts from the last accepted
parameters using the remaining evaluation budget. It reuses the existing
LOCK/MORPHEUS trust-region least-squares implementation and covariance
whitening. Experimental rows and Gaussian QM predicate rows retain separate
chi-square diagnostics. Reported convergence requires the shared statistical
stationarity test. These checks qualify numerical reduction in supplied
LAM/N spaces; they do not certify electronic-structure accuracy, primitive
basis convergence, or a new molecular experimental fit.

## Physical response, fit-region checks and prediction information

### Physical QM parameters through a moving LAM contraction

`PhysicalSpinLAMProducer` wraps an existing `PhysicalLAMProducer`. Its data
specification and SMITH charts supply geometry, PES and mass-metric
coefficient directions; no molecule-specific angular callback is needed.
`lam_span_response` computes the normal response of the LAM span, sharing one
discarded-space solve across parameters. The new `physical_spin_matrices`
then applies the full product rule to native scalar, rank-2, spin-momentum
and electric-dipole contractions. Constant/surface override semantics remain
fixed; a field derivative requires an explicit base field. Electronic tensor
or dipole dependence must be supplied by the QC model when it is variable;
it is not inferred from geometry without electronic information.

The contracted space is aligned to one anchor by the unitary polar factor
of the overlap. Its analytic Sylvester derivative removes arbitrary internal
eigenvector rotations. A lost overlap rank rejects the chart. The angular
producer is the same native Wigner assembler; spin-free matrices use a full
rotational product basis, avoiding derivatives of spin-free eigenvectors.
The coordinate grid, masses, primitive discretization and body-frame
convention stay fixed. Explicit body-frame transport metadata are rejected
by this adapter; all coefficient directions must already be expressed in
one common frame. The discarded response-state budget must be converged
separately, along with primitive and retained LAM spaces.

```python
from matrix_rovib.api import (
    build_physical_lam_producer, PhysicalSpinLAMProducer,
    AdaptiveNativeSpinEvaluator, fit_native_spin_reduced,
    spin_prediction_uncertainty,
)

surfaces = build_physical_lam_producer(specification)
physical = PhysicalSpinLAMProducer(
    surfaces, system="sample", parameter_names=parameter_names,
    model=spin_model, two_f_values=two_f_values, lam_states=lam_states,
)
models = physical.initial_models(initial_values, active_lam_states=(0,), maximum_order=4)
evaluator = AdaptiveNativeSpinEvaluator(
    models, physical, order=4, initial_values=initial_values,
    residual_budget_MHz=frequency_budget_MHz / 2,
    frequency_budget_MHz=frequency_budget_MHz, strength_budget=strength_budget_D2,
    maximum_rebuilds=3, maximum_retained_dimension=512,
)
fit = fit_native_spin_reduced(
    evaluator, observations, initial_values,
    lower=lower, upper=upper, scales=scales, priors=qm_rows,
    maximum_evaluations=100, covariance=experimental_covariance,
)
new = evaluator.evaluate(fit["parameters"], prediction_rows)
uncertainty = spin_prediction_uncertainty(
    new["values"], new["jacobian"], fit["information"],
    numerical_comparisons=independent_refinement_differences,
    observable_units=prediction_units,
)
```

Variables above are declared project data and budgets. Observation rows use
`lower=(two_F, reference_index)`, `upper=(two_F, reference_index)`, `value`,
`uncertainty`, and `kind="frequency"` or `"strength"`; unresolved exact
partners can be selected as index groups. Frequency rows are in MHz and
native strength rows in D2. Gaussian QM rows use `index`, `mean`, `sigma`.

### Accepted-point model reconstruction

`AdaptiveNativeSpinEvaluator` freezes projectors during each inner fit.
Every evaluated trial checks physical Ritz residuals, external separation,
and frequencies/strengths against a higher coupling order. The higher-order
check computes values without an unnecessary parameter-Jacobian batch.
On failure it requests an outer reconstruction, without promoting a rejected
point or silently changing its objective. The fit restarts at the last
accepted parameters. One full reference per F there identifies the tracked
roots, closes near-degenerate groups and checks observables. Repeated
failures enlarge the retained space. Reconstruction and dimension limits
lead to a permanent, explicitly labelled full-solver fallback.

`model_history` records anchor values, trigger, generation, dimensions and
reference checks. Nested-order differences are error estimates; the checks
cover evaluated trials and accepted anchors, not every point of a continuous
parameter box. They do not certify primitive-basis or QC-surface accuracy.

### Correlated prediction covariance and QM information

The fit returns `information` and `prediction_uncertainty`. Experimental
covariance whitening is retained. With whitened Jacobians Je and Jq,
C = (Je.T Je + Jq.T Jq)^(-1) on identified directions. Source components
Ce = C Je.T Je C and Cq = C Jq.T Jq C sum to C, so QM predicate information
is not added a second time. `qm_variance_fraction` describes each identified
parameter; unresolved directions and null-sensitive predictions are flagged,
not given false finite intervals. Declared parameter scales define rank tests.
These are local linear Gaussian diagnostics with absolute observation errors,
without an empirical residual-variance rescaling.

`spin_prediction_uncertainty` propagates full observable correlations, the
experimental/QM source components, and optionally distinct external QM
inputs with their parameter cross covariance. The full joint covariance
must be PSD. Numerical refinement differences are summed as an additive
absolute envelope, separately from statistical standard uncertainties.
Absent comparisons remain unavailable. A full represented solve has zero
coupling-elimination error; it does not have zero primitive-basis or QC error.
The interval is conditional on the supplied model and comparisons. A
calibrated physical-model discrepancy still requires independent validation.
