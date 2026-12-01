# MATRIX-GFN2 symmetry benchmark

This benchmark compares the unreduced AO calculation with the frozen
ORACLE-to-MATRIX-GFN2 symmetry route.  Each calculator is warmed up once; the
reported ISCF time is the median of the requested repetitions and excludes
model construction, the final analytic gradient, and property expansion.

The matrix-memory columns count stored FP64 elements for one dense matrix and
for its compact symmetry blocks.  They do not claim to be process peak RSS.
The JSON record also contains iteration counts and energy/gradient parity so
that convergence changes cannot be mistaken for algebraic speedup.

Example:

```bash
export MATRIX_DISABLE_AUTOCALIBRATION=1
export VECLIB_MAXIMUM_THREADS=1
export OMP_NUM_THREADS=1
python benchmarks/gfn2_symmetry/run_benchmark.py \
  --repeats 3 \
  --hardware-label "Apple M3 Pro (12 cores), Accelerate single-thread" \
  --output benchmark.json \
  --latex-output benchmark-rows.tex
```

The committed reference record covers C2v, D6h, Td, and Oh, the D5h/D5d
eclipsed/staggered ferrocene pair, and a growing Oh series.  Synthetic Oh
members test scaling of the algebra and are not intended as chemically stable
structures.  `plot_benchmark.py` generates the manuscript timing figure from
the JSON record.
