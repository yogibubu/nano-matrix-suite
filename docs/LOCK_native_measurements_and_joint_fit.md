# Native LAM statistics, observables and isotope refinement

The existing `matrix lock fit-lam` accepts resolved lines and explicitly declared
unresolved measurements. `matrix lock fit-global joint.json --out fit.json`
also accepts `matrix.lock.global_lam_spectral_fit.v1` for native Fourier/DVR models.
The ordinary rigid/spin global-fit schema retains its existing implementation.

## Correlated experiments and QM predicates

Native requests can include `covariance_MHz2`, `predicate_covariance`, and
`prior_covariance`, in the corresponding input order. A covariance must be
symmetric positive definite, with a diagonal equal to the declared variances.
Observation weights divide the experimental covariance by sqrt(weight_i weight_j).
Only the training marginal enters the objective; validation is never conditioned
on its observed frequencies. QM information contributes Gaussian penalty rows.
Do not repeat a shared QC prior in every isotope request.

Whitening uses triangular solves. Absolute parameter covariance uses an SVD of
the scaled Jacobian, avoiding squared conditioning in normal equations. A
pseudoinverse does not determine null directions: inspect rank and convergence.
The statistical stopping criterion measures the joint whitened correction and
each experimental displacement in its original marginal sigma units, including
when the measurements are correlated.

## Unresolved observables

Replace `lower`/`upper` on an observation with:

```json
{
  "label": "unresolved pair",
  "frequency_MHz": 1234.5,
  "uncertainty_MHz": 0.01,
  "weight_mode": "native",
  "components": [
    {"lower": {"J": 0, "reference_index": 0}, "upper": {"J": 1, "reference_index": 0}},
    {"lower": {"J": 0, "reference_index": 0}, "upper": {"J": 1, "reference_index": 1}}
  ]
}
```

`fixed` (the default) uses positive supplied component weights. `native` uses
dipole line strengths and nuclear spin weights, multiplied by any supplied
component weights. Supply a dipole surface or request-level `dipole_au: [a,b,c]`.
With optional `temperature_K`, the same frequency, stimulated-emission and lower
state population factors as the native catalog enter the weights. The partition
function and energy zero cancel in the normalized centroid. Without temperature,
weights are line strengths, not thermal absorption intensities.

The centroid derivative includes both component frequency derivatives and
`sum((frequency - centroid) * dStrength) / sum(Strength)`. Eigenvector responses
use deflated, matrix-free Sternheimer solves, including the moving contraction
and dipole projection. Complete degenerate multiplets are summed to eliminate
arbitrary eigenvector phases and rotations. A parameter that splits an assigned
unresolved multiplet, a degenerate truncation boundary, insufficient roots, or
an unconverged response is rejected instead of silently approximated. These are
unresolved-component centroids, not a fitted instrumental line profile.

## Shared PES, different isotope Hamiltonians

A joint request contains `systems: [{"name": "parent", "surface": "parent.npz"}, ...]`
for the CLI, and `datasets: [{"system": "parent", "request": <native fit request>}, ...]`.
Each system appears once; its native request can contain both training and
validation measurements. File paths are relative to the joint request.

Global variables bind declared local variables through explicit affine targets:

```json
{
  "name": "barrier_scale",
  "initial": 1.0,
  "scale": 0.1,
  "targets": [
    {"system": "parent", "path": "potential.scale"},
    {"system": "isotope", "path": "potential.scale"}
  ]
}
```

Equal physical PES coefficients can therefore be refined against several isotope
spectra while each mass-specific surface retains its own F, rho and rotational
metric. No scalar reduced-mass approximation is imposed on those tensors.
Local parameters not targeted remain fixed. Duplicate targets, invalid affine
maps and incompatible bounds are rejected. Shared QM predicates reference the
global variable `name`; correlated global prior and predicate blocks are supported.

The Python API `fit_global_lam_spectra(surfaces, request)` reuses native cached
solves, state tracking and Jacobians. `fit_isotopologue_tunneling_results(results,
request)` first constructs surfaces with the existing SMITH/Qim isotope adapter.
The numerical optimizer and SVD kernel are shared with the MORPHEUS fitting
infrastructure. Results include global covariance and its projection onto all
local physical parameters, preserving correlations between isotopes. This does
not identify a general LAM tensor with effective A/B/C constants: transfer to a
semi-experimental structural fit still requires a defined physical observable.

## Moving contracted basis and restart

Analytic native Jacobians now include the derivative of the K contraction. The
energy derivative is the direct expectation plus
`2 Re <dPsi_basis | (H - E) Psi>`. Retained/discarded local gaps determine the
normal subspace derivative; finite-group orbit closure is differentiated at
constant rank, including non-Abelian actions. Operator actions stay factorized;
no full product Hamiltonian is required. `basis_response_states` controls the
additional LAM states used in the outer basis response and needs convergence
qualification alongside the usual spectral cutoffs.

Global `options.checkpoint_path` records the accepted values, trust radius and
damping. `options.resume_checkpoint` restores them. A scientific contract hash
checks assignments, targets, grids, potentials and kinetic/rotational surfaces.
Changing the evaluation budget or output path is allowed; changing the physical
problem is rejected. A rank-deficient or exhausted fit is not reported converged.

Tests use independent eigensolutions and synthetic known parameters. They qualify
these algorithms; they do not establish new experimental accuracy claims.
