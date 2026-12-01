# Final variable-projection qualification

The general numerical kernel eliminates declared amplitude, baseline and slope
coefficients by scaled SVD / bounded linear least squares. The augmented space
contains the full training-channel covariance and the full QM blocks, retaining
linear/nonlinear predicate correlations. The exact reduced response includes
the nonzero-residual term on each fixed active set. The shared LOCK/MORPHEUS
trust-region kernel optimizes only the remaining variables; full-problem rank
and statistical stationarity certify the result.

The five-variable native synthetic profile reduces to three nonlinear
variables. Joint and projected recovery differ by at most 1.615e-8 in the
recorded parameter units and 1.199e-7 in signal predictions. The maximum
absolute joint-covariance entry difference is 1.325e-14. Both modes use the
same input uncertainties and stopping tolerances; neither rescales the
supplied noise. The three-repeat warmed benchmark gives a joint/projected
median time ratio of 1.243 on this small example. Both visit four distinct
native parameter points: no reduction in diagonalization count is claimed.

Additional deterministic tests check the exact reduced derivative at nonzero
residual, full channel and QM covariance with cross-block correlations,
active coefficient bounds, linear-rank failure, joint covariance equivalence,
and an entirely linear profile requiring one coefficient solve and no
nonlinear iterations. Gaussian covariance is withheld at active bounds or
rank deficiency; it is not replaced by zero errors for eliminated variables.
Path and path-pattern QM predicates use the native selector expansion.

- Existing numerical and GUI regression: **751 passed in 50.97 s**.
- Final targeted profile regressions: **11 passed** (see log).
- Ruff and diff whitespace checks pass.

Only bounded noise-free synthetic spectra are used. No molecular model,
experimental fit, manuscript submission archive or remote installation is
changed by this numerical qualification. Timing is not a universal speedup
claim. Variable projection does not establish a global nonlinear minimum;
active-set changes are piecewise smooth. Covariances are local Gaussian
curvature conditional on the declared model, not model-error intervals.

Reproduction: `examples/lock/spectral_profile_review/compare_projection.py`
and `tests/test_matrix_lock_profile_variable_projection.py`. The provenance
records the qualified source state before the requested commit.
