# Qualification record: automatic metal coordination

Source base before this change: `61c5e75a098fe303de9601373e0f8c5728fcf52e`.
The candidate is bound by the chemistry source hashes in the two results JSON
files; the committed tests and implementation are the reference, not a remote
build directory.

- `organic_reference.json`: pre-change numerical state from the read-only CNA
  audit (methane, ethane, benzene and methanol); includes coordinates, graph,
  bond orders and descriptors. Original input provenance is in the report.
- `cluster_geometries.json`: existing Ag20 Td fixture and the Ag8 metal subset
  extracted from the archived Ag8–pyridine geometry. No reoptimization/QM.
- `oracle-results.json`, `mac-results.json`: host identity, native build,
  source hashes, cluster values, switch jets and real MPS comparison.
- `oracle-tests.log`, `mac-tests.log`: final complete selected regression.
- `oracle-build.log`, `mac-build.log`: native compilation on each platform.
- `qualify.py`: remote-only reproduction of numerical evidence.

The source was copied into isolated test candidates at
`~/runs/oracle-metal-cna-20261230` on each host. Normal installations and running
jobs were not replaced. Tests used `~/.venvs/matrix/bin/python` with the
candidate chemistry package first in the source path, one BLAS/OpenMP thread.
No calculations were run on the laptop.

Build from `packages/matrix-chem` with `python setup.py build_ext --inplace`.
From the candidate root:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
python -m pytest -q -p no:cacheprovider \
  tests/test_metal_coordination.py \
  tests/test_matrix_chem_native_topology.py \
  tests/test_matrix_oracle_primitives.py \
  tests/test_matrix_zaff_synthon_nonbonded.py
```

Oracle: 95 passed, 1 skipped (MPS hardware). Mac Studio: 96 passed, including
MPS. Native capability is exercised by the tests; a missing extension must not
be mistaken for a completed native qualification. Use `qualify.py` with the
candidate `packages/matrix-chem/src` on `PYTHONPATH` to reproduce the additional
results. The source checks ignore macOS AppleDouble metadata, not source files.

See `docs/reports/ORACLE_METAL_COORDINATION_20261230.md` for equations, reference
provenance, automatic output and the separation from legacy covalent CNA.
