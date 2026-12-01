# ARCHITECT + APOC Gaussian/ORCA/PySCF benchmark

This benchmark exercises the complete public contract on formaldehyde at one
fixed Cartesian geometry and at B3LYP/6-31G(d) in every backend. Gaussian/GDV,
ORCA and PySCF each provide a Cartesian Hessian, CM5 charges and the complete
Mayer bond-order matrix. APOC normalizes the electronic observables and
ARCHITECT independently compiles and validates one ZAFF field per backend.

```bash
python tools/benchmarks/architect_apoc_cross_backend.py all \
  --workdir benchmarks/architect_apoc_formaldehyde/run \
  --gdv gdv --orca orca --orca-2mkl orca_2mkl \
  --pyscf-python pyscf-python --nproc 8
```

The run is intentionally not part of the fast CI suite. `manifest.json`, the
three native QM folders, the three enriched states and ZAFF fields,
`results.json`, and `results.md` form the reproducibility bundle. The benchmark
compares backend results quantitatively but does not require numerical identity
between independent electronic-structure implementations.
