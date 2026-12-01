# Qualified physical models and derivative reuse

These additions extend the working tree after the JCP source freeze at
`b7c28d80892311fc5fb9f87405e1b1610d36e8ec`. They do not change the frozen
submission archives or manuscript results.

## Coordinate-dependent kinetic coefficients

`matrix_rovib.api.reduce_lam_kinetic_dependence(surface)` forms a mean kinetic
model from a supplied coordinate-dependent surface. In the reference frame,
the quadratic coefficients in the `(p, J)` basis are

```
Q(q) = [[ F(q),             -F(q) rho(q).T ],
        [-rho(q) F(q), R(q) + rho(q) F(q) rho(q).T ]].
```

The function averages this complete matrix, then reconstructs `F`, `rho`, and
`R` using the Schur complement. Independent averages of those three fields
would describe a different Hamiltonian. `retained_fraction` in `[0, 1]`
interpolates between the mean matrix and the original matrix. Convex averaging
preserves positivity; the implementation rejects loss of positive definiteness
at working precision. Uniform weights refer to LOCK's flat primitive measure.
Explicit weights must be nonnegative and share the grid shape. They are not
inferred from fitted populations. Symmetry invariance of user-supplied weights
must be established separately.

The potential, geometric scalar completion, higher-order operators, dipoles,
and spin fields remain unchanged. A mean model therefore isolates the
quadratic kinetic approximation. It neither produces missing QC data nor
replaces multidimensional surface construction in SMITH/TRINITY.

`compare_lam_kinetic_models(surface, request, frequency_tolerance_MHz=...)`
compares assigned frequencies after state-overlap tracking. Supply a
materialized surface and a zero-variable request. The reported tolerance is
an approximation budget; passing it does not establish experimental accuracy
or numerical basis convergence. Tracking and truncation failures propagate.
For a fitted request, opt in with:

```python
request['options']['kinetic_comparison'] = {
    'frequency_tolerance_MHz': 0.001,
    'retained_fraction': 0.0,
}
```

The diagnostic materializes accepted coefficients without applying their
offsets twice. It re-solves the full materialized surface, and records its
difference from accepted fit frequencies. This difference matters when a fit
used a frozen Galerkin span: changing that span is a separate approximation.

## Nonlinear model hierarchy

```python
from matrix_rovib.api import LAMModelCandidate, fit_lam_model_hierarchy

# Each request declares options['basis_convergence']; each measurement has
# a unique label, frequency, uncertainty and training/validation role.
result = fit_lam_model_hierarchy(
    [LAMModelCandidate('mean', mean_surface, mean_request),
     LAMModelCandidate('coordinate-dependent', full_surface, full_request)],
    validation_tolerance=0.05,  # whitened RMS units, chosen before fitting
    allow_predicate_supported=True,
)
selected_fit = result.selected_result  # None when every model fails the gates
report = result.to_dict()
```

Candidates can also represent declared TRINITY mode contractions or operator
hierarchies. Candidate generation and the physical sufficiency of QC surfaces
remain separate from model comparison. The driver currently supports resolved
assigned lines and Gaussian linear loss. It checks common measurement labels,
values, uncertainties, covariance and roles before any fit. The caller must
ensure those labels identify the same physical measurements across models.
The existing solver qualifies and, where needed, enlarges the basis before
and after every nonlinear fit; parameter predicates are retained.

The selector requires both statistical stationarity and numerical qualification.
Physical parameter scales enter SVDs directly, without forming normal equations.
Experimental and augmented ranks are reported separately. Predicates and priors
may resolve a direction only when `allow_predicate_supported=True`; they never
enter the experimental RSS, observation count or BIC. The BIC score retains the
existing estimated-common-residual-scale convention. Prospective residuals are
audit-only and are never used to choose a model. Among candidates within the
declared validation RMS tolerance of the best eligible model, the fewest
parameters are selected. Validation is therefore a model-selection set; an
independent prospective set is needed for a subsequent predictive claim.

The lower-level `ModelCandidateEvaluation` / `select_model_hierarchy` API also
supports these gates. Set `require_qualification=True` for production selection.
Legacy diagnostic callers retain their previous opt-in qualification policy.

## Derivative acceleration

Within each physical-point Jacobian evaluation, primitive Hamiltonian and
momentum actions are prepared once and shared read-only across derivative
columns. The workspace is local to the evaluation and retains its exact
surface and basis objects. Do not mutate input arrays during its lifetime;
changed coefficients or eigenbases require a new workspace.

Hellmann–Feynman actions are evaluated only for levels referenced by the
assigned transitions. Moving contraction derivatives retain the full Ritz
response, where unobserved levels can contribute. Existing C++ assembly,
parallel execution and exact optimizer/workspace restart mechanisms are reused.

The qualification record and benchmark are in
`docs/reports/lock_postfreeze_qualification_20261019.json` and
`docs/reports/lock_postfreeze_response_benchmark_20261019.json`.
Reported acceleration refers to Jacobian evaluation, not end-to-end fitting.

The benchmark can be repeated from the repository root in the configured
MATRIX source environment:

```sh
python tests/benchmarks/lock_response_reuse.py
```

It loads the frozen derivative assembler from Git, evaluates both assemblers
on the same eigensystems, checks numerical agreement, and times nine
interleaved repetitions with one BLAS thread. Its baseline numerical kernel
dependencies are shared with the current checkout. Output goes to
`build/lock_postfreeze/response_benchmark.json`. Small cases show roughly
1.1x speedups; the larger synthetic one- and two-LAM cases show 2.86x and
3.40x. These measurements do not imply a corresponding reduction of total
molecular fit time.
