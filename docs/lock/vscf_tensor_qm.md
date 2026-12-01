# Tensor contraction, numerical qualification and correlated QC predicates

The production bridge `build_nmode_lam_surface` accepts transverse n-mode
potentials and optional property expansions. The implementation reuses the GF
VSCF modal solver, the native LOCK state tracker, numerical qualification and
correlated MORPHEUS/LOCK least squares. No molecule-specific operator or fitted
correction is introduced.

## Coordinate-property expansions

Each entry of `specification['tensor_surfaces']` declares:

```python
{
    'coefficients': coefficients,       # (path, term, *tensor_shape)
    'active_powers': active_powers,     # (term, active_dimension)
    'contracted_powers': modal_powers,  # (term, transverse_mode_count)
    'coefficient_frame': 'reference',
    'reference': 'absolute',            # or 'increment' with an existing field
}
```

Powers refer to the coordinates of the supplied GF potential, including its
normalization; coefficients must use those same coordinates. The active grid
shares the existing bridge convention: path on axis zero, confined active
coordinates on later axes. Tensor components must already be in the common
reference body frame. The bridge does not infer a frame from component arrays.

Available fields are `F_MHz`, `rho`, `R_MHz`, `quadratic_kinetic_MHz`, `dipole_au`,
`geometric_potential_MHz` and `spin_tensor_surfaces_MHz.<native field name>`.
Native spin tensors retain their existing packed six-component convention.
Each polynomial is averaged in the converged transverse product VSCF state at
that path and active-grid point. GF accumulates only the requested moments;
there is no additional retained grid of modal eigenvectors.

If F or rho fluctuates, supply **all three absolute F, rho and R expansions**,
or directly supply the complete absolute quadratic form. With momentum order
`(p_LAM, J)`, the form is

```
Q = [[F,        -F rho.T],
     [-rho F,   R + rho F rho.T]] .
```

The adapter constructs the polynomial products before taking expectations,
then reconstructs effective F, rho and R by the Schur complement. Thus
`<rho F rho.T>` is preserved. Averaging F, rho and R independently would discard
these correlations. Nonpositive kinetic forms are rejected without clipping.
An absolute R-only expansion is also supported when F and rho remain supplied
fields. With no property expansions, the original tensor objects are retained.

These are coordinate-multiplication expectations in a product VSCF state.
They do not add transverse momentum operators, Born–Huang terms, or correlated
VCI wavefunctions that were not supplied by the physical model.

## Coupling and numerical budgets

```python
from matrix_rovib import select_nmode_couplings

selected = select_nmode_couplings(
    base_surface, fixed_request, specification, coupling_blocks,
    frequency_budget_MHz=0.01,
    numerical_policy={
        'numerical_fraction': 0.25,
        'maximum_vscf_quanta': 24,  # must exceed the production setting
        'vscf_quanta_step': 2,
        'native': {
            'axes': ['grid', 'lam_states', 'fourier_cutoffs',
                     'k_contraction', 'roots', 'response_states'],
            'maximum_grid_sizes': grid_limits,
        },
    },
)
assert selected.report['qualified']
assert selected.report['basis_convergence_certified']
# Continue with the returned surface and transported/qualified request.
surface, request = selected.surface, selected.request
```

For every screened physical model, LOCK independently checks native numerical
axes and a larger transverse harmonic basis. If necessary, it increases the
VSCF basis until the declared maximum. Full-reference and candidate numerical
estimates are added to the absolute selected-minus-full frequency change.
They cannot cancel physical omission errors. The default numerical allocation
reserves 25% of each line's total budget, shared by full and reduced models.

The report records every VSCF enlargement, native independent and joint
refinement, numerical envelope, coupling difference and combined estimate.
Exhausted refinement budgets cannot certify convergence. Without a numerical
policy, the original physical selector remains available and explicitly does
not certify basis convergence.

Qualification applies to the requested frequencies, supplied coupling blocks
and tested numerical axes. Refining the represented grid interpolates supplied
PES/tensor information; it does not add electronic-structure samples. The
estimates are convergence diagnostics, not rigorous error bounds. Checking only
`lam_states`, as in the small analytic example, is not a physical grid test.

## Propagating a correlated QC covariance

```python
from matrix_rovib import propagate_nmode_qm_uncertainty

report = propagate_nmode_qm_uncertainty(
    base_surface, fixed_request, specification, coupling_blocks,
    qm_parameters, qm_covariance,
    contracted_outputs=physical_functionals,
)
assert report['qualified']
fit_request['predicates'] = report['predicates']
fit_request['predicate_covariance'] = report['predicate_covariance']
```

A QM parameter is a zero-centered increment with a name, units, positive finite
difference step, and one or more explicit coefficient targets. For example,
a common change in a rotational coefficient along the path is

```python
{
    'name': 'A reference', 'units': 'MHz', 'step': 0.01,
    'targets': [
        {'path': ['specification', 'tensor_surfaces', 'R_MHz',
                  'coefficients', point, 0, 0, 0]}
        for point in range(path_count)
    ],
}
```

Targets can address one-mode PES coefficients, transverse frequencies,
property coefficients, or coefficients of declared active/contracted coupling
blocks. A target may carry a finite nonzero `factor` to describe a linked
physical direction. Solver controls, integer powers and mode indices cannot
be uncertainty targets. Perturbed transverse frequencies move the harmonic
ZPE reference consistently before the anharmonic correction is applied.

A contracted output declares `name`, `field`, explicit `weights` of the same
shape as that field, and an optional scalar `offset`. This linear functional
can implement a field sample, supplied quadrature, or coefficient projection.
For export as a native predicate, also declare a valid native `fit_path` and
choose weights/offset consistent with that fitted variable's units and origin.
For example, `R.offset.0.0` needs an offset relative to its reference surface,
not an absolute rotational constant. A dipole output can be propagated without
being exported to a Hamiltonian parameter. Deterministic zero-sigma outputs
cannot become finite-sigma predicates. The existing native whitening requires
a positive definite exported predicate covariance; dependent functionals can
be propagated without `fit_path`, but cannot be exported as independent
predicates. No artificial diagonal noise is added to make them invertible.

Every displaced model is recontracted and its assigned states tracked. The
pipeline compares symmetric differences at h and h/2, then propagates the
**full** covariance as `J C J.T`. It returns contracted covariance, frequency
covariance and their cross covariance, as well as the native correlated
predicate payload. Check `qualified` before using that payload. Positive
semidefinite coefficient covariance is supported; no diagonal approximation,
empirical inflation, or clipping of invalid physical samples is used.

This is a local delta-method uncertainty calculation. Step stability does not
establish nonlinear uncertainty coverage, basis convergence or missing-physics
accuracy; those require separate checks. QC covariance must come from the
producer/user and is never inferred from experimental fit residuals.

## Reproducible checks and molecular profile

Run the analytic production example from the repository root:

```sh
python examples/lock/vscf_tensor_qm/workflow.py --out build/tensor_qm_example.json
```

It checks tensor contraction, physical compression plus VSCF/LAM convergence,
and acceptance of two correlated rotational predicates by the native fit. It
uses analytic supplied fields, not measured QM errors.

The independent molecular performance qualification uses the primary acetone
fixture: 671 assigned components, 621 unresolved features, 38 linear
coefficients and two linked motion parameters, six nonlinear iterations.

```sh
python tests/benchmarks/lock_molecular_profile.py --baseline --out build/before.json
python tests/benchmarks/lock_molecular_profile.py --out build/after.json
```

The historical baseline loads both fitter and kernel from `caaba1848` in
isolated modules. The accelerated implementation shares point-local
Hamiltonian blocks between linear and motion derivatives, computes only
requested linear derivatives, and constructs transitive energy-degeneracy
components once per eigensystem. Parallel block execution and default public
solver behavior are preserved. There is no persistent cache across parameter
points.

The recorded single-thread profiled fit changed from 43.0402 s to 14.4790 s
(**2.973 times faster**) with exactly identical 671 final frequencies and
iteration histories. These are measurements on one host, not a universal
speed guarantee. The benchmark reports cumulative timings (which overlap).
See the dated qualification report for inputs, hashes, regression and limits.
