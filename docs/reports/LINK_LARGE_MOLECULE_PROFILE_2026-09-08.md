# LINK large-molecule initial profile

## Reproducibility boundary

The initial kernel profile was run on 2026-09-08 on an Apple M3 Pro with
38,654,705,664 bytes of physical memory, Python 3.13.11 and NumPy 2.3.5. Each
dimension ran in a fresh process. Timings are report-only; the benchmark script
and machine-readable output are stored under
`benchmarks/link/large_molecule_optimizer`.

The measurement isolates the current dense minimum-step algebra. It excludes
electronic calls and SONIC construction so backend startup cannot be confused
with optimizer scaling.

## Ordered bottlenecks

1. The full Wilson metric is materialized as `dx/dq @ (dx/dq).T`, then
   diagonalized every minimum-step construction. This is O(n^2) storage and
   O(n^3) work.
2. The stored optimizer Hessian is dense. Minimum conditioning diagonalizes it
   in the orthonormal metric chart, and RS-RFO may repeatedly diagonalize an
   augmented dense matrix while bracketing a trust shift.
3. SONIC Wilson rows are initially available through SMITH's sparse runtime,
   but LINK calls `to_dense()` before the global pseudoinverse. This is a
   separate O(n * 3N) allocation and blocks an overall linear-memory claim.
4. Dense B/B-prime and Hessian congruences are explicit in initial/final
   curvature paths. They are scientifically separate from the iterative
   limited-memory step model and must remain opt-in where exact curvature is
   requested.
5. Coordinate construction and external-process overhead are measurable but
   do not explain the cubic step-model growth. Existing measured construction
   totals are 0.376 s for pagodane (114 coordinates), 1.840 s for ferrocene
   (57), and 4.296 s for C60 (174); a controlled small Gaussian case attributes
   most elapsed time to process/artifact boundaries, not SONIC construction.

## Dense kernel measurements

| Active coordinates | One dense matrix | Component time | Peak RSS |
|---:|---:|---:|---:|
| 96 | 0.07 MiB | 0.0010 s | 37.8 MiB |
| 192 | 0.28 MiB | 0.0040 s | 40.8 MiB |
| 384 | 1.12 MiB | 0.0183 s | 52.1 MiB |
| 768 | 4.50 MiB | 0.1025 s | 115.3 MiB |
| 1,536 | 18.00 MiB | 0.7136 s | 275.6 MiB |
| 3,072 | 72.00 MiB | 6.5143 s | 946.0 MiB |

At 3,072 coordinates, the metric and Hessian diagonalizations alone consumed
5.28 s (81.0% of the measured components). Doubling from 1,536 to 3,072 raised
component time by 9.13x, consistent with the expected cubic regime, while peak
RSS increased by 3.43x because several dense temporaries coexist.

## Bounded-memory comparison

With a fixed history of 12 secant pairs, the L-BFGS kernel stores exactly
`2 * 12 * n * 8` bytes. At 1,536 coordinates it stored 0.281 MiB and formed a
direction in 0.000150 s; at 3,072 it stored 0.5625 MiB and took 0.000175 s.
The corresponding dense 3,072-coordinate kernel took 6.5143 s and reached
946.0 MiB RSS. The L-BFGS fresh process reached 39.7 MiB RSS at the same rank;
this process number includes Python and NumPy and is not attributed wholly to
the secant state. At 16,384 coordinates the exact secant storage was 3.0 MiB
and direction time was 0.000391 s.

These measurements establish bounded O(mn) step-model storage and work for
fixed history `m`. They predate the certified bordered-direct-sum solve and do
not include its cost; the dense Cartesian-from-internal output and Wilson
metric still prevent an end-to-end linear-memory claim.

## Consequence for implementation

The production increment removes the dense Hessian and its cubic step solve
through bounded L-BFGS, with explicit rank/memory gates and dense RFO as the
unchanged default. SMITH now supplies an exact support-derived bordered
direct-sum certificate for typed ONIC, and LINK uses local leaf inverses plus a
small separator Schur complement only after re-verification. Numerical
thresholding alone is not used to assert decomposition. Overall O(n) memory is
still not claimed because the realized Cartesian map and metric remain dense.
