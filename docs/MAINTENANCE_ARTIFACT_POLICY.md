# MATRIX artifact policy

MATRIX keeps three classes of non-source material separate:

- `benchmarks/`: reproducible inputs and manifests; generated results remain
  ignored unless explicitly promoted as a reviewed reference result.
- `data/`: scientific libraries and canonical reference data; these are never
  removed by routine maintenance.
- `tmp/`, build directories, caches, bytecode and `*.egg-info`: disposable
  artifacts removed by `tools/maintenance/clean_matrix_artifacts.sh`.

Archive or obsolete scientific results must be moved deliberately to the
archive area and reviewed separately. Routine cleanup never deletes benchmark
inputs or library records.
