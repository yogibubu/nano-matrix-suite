# LOCK dense/matrix-free crossover

The reproducible driver is
`tools/benchmarks/lock_matrix_free_crossover.py`; its complete machine-readable
output is `docs/reports/lock_matrix_free_crossover_20261015.json`.

On the recorded Apple Silicon run, the first measured matrix-free wins were:

| problem | first measured dimension | dense / matrix-free time |
| --- | ---: | ---: |
| one-dimensional primitive DVR | 2048 | 1.50 |
| multidimensional primitive DVR | 576 | 1.54 |
| contracted LAM--rotation block | 1488 | 1.81 |

The automatic policy therefore uses the matrix-free primitive solver at 2048
grid points for one-dimensional LAMs and at 512 points for multidimensional
LAMs. Contracted LAM--rotation blocks switch at dimension 1024 when no more
than one third of the spectrum is requested. The earlier dimension-512 rule
made the iterative coupled solver about 2.5 times slower at dimension 720.

Dense and iterative eigenvalues agreed within `1.8e-7 MHz` for every primitive
case and within `7.7e-9 MHz` for every coupled case in the report. During this
benchmark, repeated ARPACK eigenvalues exposed a non-orthogonal contracted
basis. LOCK now orthonormalizes degenerate eigenspaces and applies a final
symmetric orthogonalization before contracting operators.

Reproduce the run with:

```bash
python tools/benchmarks/lock_matrix_free_crossover.py \
  --out docs/reports/lock_matrix_free_crossover_20261015.json \
  --repeats 2
```
