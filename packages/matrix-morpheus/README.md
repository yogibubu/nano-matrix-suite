# matrix-morpheus

MORPHEUS performs correlated, semiexperimental structural refinement from
rotational data for multiple isotopologues. It consumes TRINITY vibrational
corrections and records covariance, whitening and provenance in its outputs.

Fragment rigidity is controlled by `[fit].rigid_fragments` or
`--rigid-fragments` / `--no-rigid-fragments`. The legacy rigid-fragment default
is preserved. Set it to `false` for a flexible fit with only the explicitly
declared constraints and soft predicates. The actual policy is recorded in the
manifest and applies to both internal and Cartesian charts.

`[fit].uncertainty_model` (or `--uncertainty-model`) selects `absolute`
(the legacy default) or `residual_scaled`. The latter multiplies the inverse weighted normal
matrix by the weighted residual sum of squares divided by the number of fit rows
minus optimized parameters. The former uses supplied observation variances
directly. Geometry tables, parameter covariance, and uncertainty diagnostics use
the same selected convention, which is recorded in the run manifest.

Cartesian representation checks use resident ORACLE and SMITH APIs and require
no repository-local legacy executable. Internal steps retain the LINK hybrid
back-transform. Exact fixed constraints trigger analytic inverse B refreshes
before recomputing their tangent. LINK receives the lossless serialized SMITH definition, including SOOP reference
vectors and fragment frames, rather than a reconstruction from kernel primitives.
Representation comparisons align rigid Cartesian frames before measuring
structural differences. Runs that exhaust the iteration budget or stall at a
topology boundary are reported as not converged, rather than certified minima.

The archived camphor input and reference geometry are frozen in
`tests/fixtures/morpheus/camphor`. Run
`python -m pytest -q tests/test_morpheus_regression_contracts.py` from the repository
root to check geometry, rotational residuals, both coordinate representations,
both covariance conventions, and explicit fragment flexibility without QM jobs.
