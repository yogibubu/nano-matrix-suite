# Adaptive native fitting and physical uncertainty

## Reusable response solver

Native intensity derivatives use a deflated Sternheimer equation. The entire
resonant eigenspace is removed. Known nonresonant Ritz states supply a spectral
inverse; a projected diagonal inverse treats the remaining space. This
preconditioner changes the iteration, not the equation. Acceptance uses the
unpreconditioned residual. Prepared operators are reused between parameter
columns; previous solutions are tested as initial guesses. The shared warm
cache has a 64 MiB default limit. A failed response is rejected.

`matrix_numerics.sternheimer.DeflatedResponseSolver` is independent of molecule,
Hamiltonian family and LAM representation. Its matrix actions use the existing
factorized operator kernels and compiled numerical libraries.

## One parallel resource budget

Joint native fits accept `options.workers`, `options.dataset_workers` and
`options.memory_budget_bytes`. The planner estimates resident roots and working
storage, schedules larger systems first, and allocates the remaining worker
budget inside each system. BLAS uses one thread during the managed fit.
Independent systems have separate caches; result order follows the request.
Resource estimates are planning estimates, not measured peak RSS.

The result includes the resource plan and response iteration/cache counters.
Changing execution worker counts does not change the scientific restart
contract. Infeasible memory requests fail before starting the fit.

## Automatic basis qualification

Add this to native `fit-lam` or global `fit-global` options:

```json
{
  "basis_convergence": {
    "frequency_tolerance_MHz": 0.00001,
    "jacobian_tolerance_MHz": 0.00001,
    "intensity_relative_tolerance": 0.001,
    "maximum_rounds": 6,
    "maximum_fit_passes": 3
  }
}
```

The default axes are Fourier cutoffs, retained LAM states, K contraction,
computed roots, outer-basis response states and coordinate-grid resolution.
Each axis is enlarged independently. State overlaps transport assignments;
resampling a grid does not authorize matching states by energy order alone.
Frequency derivatives are compared per declared parameter scale. When a dipole
surface/vector is available, component strengths and their derivatives are
also checked. Missing dipole information is recorded, not certified.

Qualification runs before and after the fit. If the fitted parameters require a
larger basis, the next fit starts at those fitted values. Global fits qualify
each isotope with its own kinetic surface. Budgets are finite: exhausted or
ambiguous calculations are not declared numerically converged.

Grid refinement interpolates the *represented* surface. It checks numerical
resolution of that interpolant, not the accuracy of the QC data. Nonperiodic
fields use cubic interpolation; surface validation still rejects an invalid
kinetic metric. Numerical tolerances do not measure Hamiltonian model error.

The standalone Python API is `matrix_rovib.converge_lam_basis(surface, request,
policy)`. Its result contains the promoted surface, request and qualification
report. `maximum_grid_sizes` and `axes` can bound an explicit qualification.

## A defined LOCK to MORPHEUS observable

Global requests can contain:

```json
"rotational_observables": [
  {"system": "parent", "lam_state": 0},
  {"system": "isotope", "lam_state": 0}
]
```

For an isolated LAM band n, expand the Hamiltonian by homogeneous rotational
order as H0 + sum La Ja + sum Qab sym(Ja Jb). The effective rotational tensor is

R_eff(ab) = <n|Qab|n> + Re <n|La Q (En-H0)^(-1) Q Lb|n>.

Q here projects out the active band. Its principal values, in decreasing order,
define the exported A/B/C constants. The virtual-band contribution retains the
physical effect of torsion/other LAM rotation coupling. Pure homogeneous
quartic and higher rotational terms do not enter this second-order definition;
quadratic pieces of covariant momentum operators do. This is a specified
zero-rotation band observable, not a direct relabeling of a fitted tensor or a
finite-J Watson fit. QC vibrational corrections supplied to MORPHEUS must use a
compatible definition and must not count the active LAM contribution twice.

Analytic sensitivities differentiate both the projected operators and the
reduced resolvent. Inactive degenerate states are handled by the resolvent;
an active degenerate band requires a matrix effective Hamiltonian and is
rejected by this scalar A/B/C interface. The virtual-state sum needs basis
qualification. A non-positive effective tensor is also rejected.

`build_lam_morpheus_handoff(fit, request)` exports these observables and their
complete covariance, including correlations between isotope records. The
existing handoff reader also accepts `joint_fit_result` and per-entry `system`.
A sourced vibrational correction is mandatory. Optional independent correction
covariance must be physically justified. Singular joint covariance is rejected:
exact shared relations require constrained structural observables, not silent
removal of zero-variance directions.

MORPHEUS preserves the shared covariance registry when selecting isotopologues
and constants. It marginalizes held-out rows and propagates the full covariance
when transforming constants to principal moments.

## Prediction uncertainty budget

Set a request-level `"uncertainty_budget": {}` to request the report.
It separates:

* parameter uncertainty, propagated with the full fitted covariance;
* numerical refinement differences, reported as an additive absolute envelope;
* model discrepancy, estimated only when independent validation data exist.

Automatic final-basis qualification supplies the numerical comparisons.
Alternatively provide `uncertainty_budget.numerical_checks`, mapping each
independent refinement axis to its signed frequency changes in observation
order. An empty set does not establish zero numerical error.

Held-out residual covariance includes measurement and parameter uncertainty,
including training/validation experimental correlations. An explicitly iid
Gaussian discrepancy variance is estimated by likelihood. Its mean residual
is reported but never subtracted from predictions. At least three validation
rows are required; this minimum alone does not establish external predictive
calibration. The method assumes validation observations were excluded from
parameter and model selection.

Conditional 95% intervals combine parameter/discrepancy standard uncertainties
and extend by the numerical envelope. They exclude uncertainty in the estimated
discrepancy variance itself. A numerical envelope is not a rigorous truncation
bound or a stochastic standard deviation. Missing validation or numerical
qualification leaves the budget incomplete. No experimental accuracy claim is
inferred from a small training RMS or synthetic algorithm tests.
