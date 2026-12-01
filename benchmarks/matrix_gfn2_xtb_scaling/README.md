# MATRIX-GFN2/native-xTB timing campaign

Run from the repository root after building the MATRIX-GFN2 native extension:

```bash
PYTHONPATH=packages/matrix-gfn2/src \
python benchmarks/matrix_gfn2_xtb_scaling/benchmark.py --repeats 9
```

The campaign measures a full energy plus analytic gradient on seven archived
members of the homologous n-alkane series from 5 to 38 atoms.  Using one
chemical family prevents changes in composition, topology, or SCF difficulty
from being mistaken for size scaling.  Both routes use one thread.  MATRIX timings are
resident calls after imports and shared-library warm-up, use a fresh calculator
for every sample to prevent density-restart acceleration, and exclude the
constructor retained by LINK.  xTB timings are complete invocations of the
native 6.7.1 executable.  Consequently this is the relevant LINK integration
comparison, not a claim that executable start-up is part of the xTB electronic
kernel.  Raw samples, iteration counts, provenance, and medians are written to
`results/timings.json` and `results/summary.csv`.
