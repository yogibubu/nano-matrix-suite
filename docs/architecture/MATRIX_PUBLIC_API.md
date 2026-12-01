# Stable MATRIX library APIs

The stable application-facing imports are the `api` modules of each scientific
package:

- `matrix_architect.api`: construction, evaluation, persistence and validated
  ZAFF fitting;
- `matrix_gf.api`: Wilson GF solution, harmonic transformation and GF/PED
  artifacts;
- `matrix_morpheus.api`: semiexperimental fit requests, results and observation
  input/output;
- `matrix_rovib.api`: LOCK surfaces, fits, contracted rovibrational models,
  hyperfine solution and workflows.

The LOCK stable API also includes production artifact chains, adaptive state
alignment, kernel profiling, model-hierarchy selection, correlated uncertainty,
general periodic/nonperiodic LAM surfaces, benchmark suites and deterministic
checkpoint execution. Their contracts and usage are documented in
`LOCK_PRODUCTION_ENGINE.md`.

The package-root facades retain their previous symbols during the compatibility
period. Set `MATRIX_WARN_LEGACY_API=1` to emit a `DeprecationWarning` when a
compatibility-only symbol is accessed. Internal modules must import their direct owner module;
new external examples must use the `api` module. Removal of a compatibility
symbol requires a major schema or package version and a repository-wide
consumer audit.
