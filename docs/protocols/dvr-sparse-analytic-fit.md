# Immutable DVR acquisition policy: dvr-sparse-analytic-fit.v1

Explicit user instruction, 24 October 2026: DVR always starts from a limited
number of qualified electronic points. Fit an appropriate analytic function to
those points and use that function to generate all intermediate/dense nodes.

## Mandatory sequence

1. Declare a finite QM sample budget independently of the DVR grid size.
2. Acquire only the declared sparse points, retaining state identity and units.
3. Choose a physically appropriate analytic form (e.g. periodic Fourier,
   polynomial double well, Morse or a coupled analytic surface).
4. Validate residuals and held-out in-budget points. Record the fit parameters,
   domain, error criterion, state identity and provenance.
5. Generate intermediate and dense potential values exclusively from the function.
6. Converge DVR grid, basis and levels using that same function: zero new QM jobs.

Automatic electronic midpoint refinement and electronic evaluation of the dense
DVR grid are forbidden. A deficient fit fails; it does not launch extra QM points.
Any later change to the finite acquisition plan requires explicit user approval.
The invariant itself can change only through a new protocol version and approval.

## Code enforcement

- ESALC acquisition rejects `adaptive=True` and enforces `qm_sample_budget`
  (default 169 total geometries; explicitly declared plans may use smaller budgets).
  The previous recursive grid doubling and midpoint QM acquisition are removed.
- Legacy 1D/2D PES grid generation evaluates analytic fitted functions. Other
  property/metric interpolation is retained; numerical eigensolvers are unchanged.
- The dedicated KeyMaker owner accepts existing training data only and contains
  no QM backend callback. It validates held-out error and final-fit residuals,
  rejects extrapolation and writes coefficients, generated grid and SHA256 hashes.
- Raw low-level numerical kernels remain usable for analytic/model-potential
  studies; they do not authorize or acquire electronic data.

## KeyMaker

Registered action: `exploitation / dvr.fit_analytic_surface`.
Immutable manifest: `dvr-sparse-analytic-fit.v1`, calculation class
`spectroscopy.variational.v1`, owner `matrix_dvr.analytic_surface`.
Atlas v26 and catalog v11 retain previous version resources.

Typed owner request schema: `matrix.dvr.analytic_surface_request.v1`.
Required fields: `training_coordinates` (sample x dimension), `energies_cm`,
`sample_budget`, `degree`, `validation_indices`, `max_validation_error_cm`,
`grid_axes`. Optional `family` is `chebyshev` (nonperiodic coupled polynomial)
 or `fourier` (1D periodic). Validation indices reserve interior points from the
same finite data budget. Periodic Fourier validation must retain both domain
endpoints to preserve the declared period. Other analytic forms can be supported
by owners obeying this invariant; they must not be silently substituted.

Outer KeyMaker request uses action `dvr.fit_analytic_surface` and an input with
role `analytic_surface_request`, pointing to the typed JSON request. The normal
calculation gateway binds the exact request and resource plan to authorization.
The fit result is `matrix.dvr.analytic_surface_result.v1`; its generated NPZ grid
contains the potential in cm-1 and all fitted parameters. No electronic keywords
or backend settings are added by this owner.

Implementation status: syntax and frozen-resource fingerprints inspected;
no numerical regression suite has been run for these changes.
