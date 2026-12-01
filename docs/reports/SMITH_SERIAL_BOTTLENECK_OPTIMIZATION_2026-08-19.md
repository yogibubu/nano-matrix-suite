# SMITH serial-bottleneck optimization results (2026-08-19)

## Purpose and scope

This report records the implementation and qualification data for the
vectorization of two remaining serial bottlenecks in the MATRIX/SMITH
production path.  It is a data handoff for a later manuscript update; no
manuscript source or PDF was modified.

The scientific model, tolerances, coordinate selection, ordering, phases,
normalization, and acceptance criteria were not changed.  No commit was made.

## Code changes

Only the following production files were changed:

- `packages/matrix-chem/src/matrix_chem/symmetry.py`
- `packages/matrix-smith/src/matrix_smith/symmetrization.py`

The changes are:

1. `_symmetry_elements_from_point_set` now screens element/radius-compatible
   image triples in bounded NumPy batches.  Batched Gram matrices replace one
   `np.allclose` call per triple.  The flattened index construction preserves
   the exact `itertools.product` order, and viable operations still pass
   through the original orthogonality and full-geometry matching gates.
2. `_project_gic_block` now caches each primitive reference tangent, builds one
   block B matrix, stacks operation transformations once, constructs each
   irrep projector with `np.tensordot`, projects all source vectors with GEMM,
   and obtains candidate B rows by matrix multiplication.  The scalar path is
   retained as a fallback for non-standard primitives.
3. Exact/quasi-symmetry analysis now uses a cache local to one analysis call.
   Its key includes atom species, Cartesian geometry bytes and shape, distance
   tolerance, inertia tolerance, and maximum rotation order.  Results are
   never shared globally or across modified geometries.  The two C60 analyses
   at distinct strict and relaxed tolerances remain intentionally distinct.

No C++ or OpenMP code was added.  The operation matching uses compiled NumPy
array kernels; the dense projector algebra uses NumPy linked to BLAS/LAPACK.
Python remains the orchestration layer.

## Scientific identity

A direct comparison was made against a detached clean checkout at
`5c93deb5`.  Pagodane, ferrocene, and C60 retained, exactly:

- symmetry-operation labels, matrices, permutations, and order;
- GIC names, families, irreps, and order;
- all GIC coefficients (maximum absolute difference `0.0`);
- the full dense analytic Wilson B matrix (maximum absolute difference `0.0`);
- candidate, primitive, GIC, rank, target-rank, and sparse-nonzero counts.

The numerical row-space residuals between reference and optimized B matrices
were `4.04e-15` (pagodane), `3.09e-15` (ferrocene), and `5.01e-15` (C60).

| System | Point group | Atoms | Candidates | Primitives | GIC | Rank | B nnz |
|---|---:|---:|---:|---:|---:|---:|---:|
| pagodane | C1 | 40 | 148 | 243 | 114 | 114/114 | 1,602 |
| ferrocene | D5h | 21 | 120 | 174 | 57 | 57/57 | 1,563 |
| C60 | Ih | 60 | 336 | 930 | 174 | 174/174 | 27,567 |

The operation matching was also compared with the former scalar
`itertools.product`/`np.allclose` implementation in 100 randomized cases,
including deliberately small batch boundaries.  Candidate content and order
were identical in all cases.

## Tests

- macOS ARM64: `521 passed in 60.60 s` for the complete selected matrix-chem,
  SMITH, ORACLE-public, primitive, topology, and Python/Fortran audit suites.
- Focused Td, Ih, all-polyhedral-family, D2d, C3v, cyclobutane, and ferrocene
  tests passed before the broad suite.
- C60 production identity was checked in every benchmark process.

## Profile comparison

The two profiles are not raw wall-time benchmarks because `cProfile` adds
substantial overhead.  They identify where work was removed.

| C60 profiled quantity | Previous optimized profile | Final profile |
|---|---:|---:|
| `_symmetry_elements_from_point_set` cumulative | 8.145 s | 0.362 s |
| `_project_gic_block` cumulative | 2.149 s | 0.529 s |
| calls to `np.allclose` | 446,468 | 35,828 |
| cumulative `np.allclose` time | 7.283 s | 0.632 s |
| primitive tangent calls | 30,582 | 21,108 |

The remaining 20,208 repeated primitive-tangent calls in the final C60
profile arise in `_frozen_gic_b_matrix_rank`, not in `_project_gic_block`.
That independent rank-audit path is now the clearest remaining optimization
candidate, but it was deliberately not changed in this task.

## One-thread pre/post wall times on macOS ARM64

Times are medians in seconds.  Each reported final/intermediate value uses
three fresh Python processes.  The clean `b3f2bd04` data are the existing
three-replica benchmark in `compiled_kernel_benchmark_arm64.json`.

| State/system | ORACLE preprocess | SMITH build | One analytic B | Total |
|---|---:|---:|---:|---:|
| `b3f2bd04` pagodane | 0.062 | 0.182 | 0.0057 | 0.250 |
| clean intermediate `5c93deb5` pagodane | 0.193 | 0.180 | 0.0055 | 0.378 |
| final pagodane | 0.191 | 0.180 | 0.0055 | 0.376 |
| `b3f2bd04` ferrocene | 0.132 | 1.664 | 0.0160 | 1.833 |
| clean intermediate `5c93deb5` ferrocene | 0.255 | 1.556 | 0.0154 | 1.826 |
| final ferrocene | 0.254 | 1.570 | 0.0154 | 1.840 |
| `b3f2bd04` C60 | 5.917 | 15.607 | 0.0411 | 21.561 |
| clean intermediate `5c93deb5` C60 | 5.776 | 4.174 | 0.0391 | 9.983 |
| final C60 | 1.337 | 2.909 | 0.0392 | 4.296 |

Relative to the clean intermediate state, final C60 speedups are 4.32x for
preprocessing, 1.44x for construction, and 2.32x end-to-end.  Relative to
`b3f2bd04`, the final end-to-end speedup is 5.02x.  Pagodane changes by less
than 1% relative to the intermediate state; ferrocene changes by about 0.8%,
within the small-run timing variability.  The larger pagodane difference
relative to `b3f2bd04` predates this optimization and belongs to the intervening
ORACLE robustness work.

## Final strong-scaling measurements

Each cell is `median total wall time in seconds (speedup relative to one
thread)`, from three fresh processes.  Thread limits were set consistently for
OpenBLAS, OpenMP, MKL, Accelerate/vecLib, and NumExpr before importing NumPy.

### macOS ARM64, NumPy 2.3.5, Accelerate

| System | 1 thread | 2 threads | 4 threads | 8 threads | 16 threads |
|---|---:|---:|---:|---:|---:|
| pagodane | 0.3759 (1.000x) | 0.3764 (0.999x) | 0.3765 (0.998x) | 0.3777 (0.995x) | 0.3783 (0.994x) |
| ferrocene | 1.8400 (1.000x) | 1.8376 (1.001x) | 1.8372 (1.002x) | 1.8251 (1.008x) | 1.8268 (1.007x) |
| C60 | 4.2958 (1.000x) | 4.2906 (1.001x) | 4.2697 (1.006x) | 4.2976 (1.000x) | 4.2739 (1.005x) |

Median absolute deviations of C60 total time were 0.0118, 0.0058, 0.0013,
0.0106, and 0.0004 s at 1, 2, 4, 8, and 16 threads, respectively.

### Oracle Linux x86_64, NumPy 2.3.5, OpenBLAS 0.3.30

| System | 1 thread | 2 threads | 4 threads | 8 threads | 16 threads |
|---|---:|---:|---:|---:|---:|
| pagodane | 0.6343 (1.000x) | 0.6661 (0.952x) | 0.6653 (0.953x) | 0.7276 (0.872x) | 0.7114 (0.892x) |
| ferrocene | 3.2649 (1.000x) | 3.2624 (1.001x) | 3.2540 (1.003x) | 3.3128 (0.986x) | 3.3270 (0.981x) |
| C60 | 7.2634 (1.000x) | 7.5504 (0.962x) | 7.5635 (0.960x) | 7.7061 (0.943x) | 7.8616 (0.924x) |

Median absolute deviations of C60 total time were 0.0073, 0.0215, 0.0440,
0.0069, and 0.0333 s at 1, 2, 4, 8, and 16 threads, respectively.

The native topology extension reports `openmp: false` on both platforms.
Increasing BLAS thread limits gives no useful scaling for these matrix sizes
and can regress Linux performance.  These results support a one-thread default
for this construction path and do not support any OpenMP or multicore-scaling
claim.

## Remaining serial work and limitations

- Python still orchestrates candidate batches, viable operation validation,
  coefficient normalization, deterministic Gram-Schmidt selection, and
  fallback handling.
- `_frozen_gic_b_matrix_rank` still reconstructs primitive tangents repeatedly
  during the final Cartesian rank audit and is the main newly exposed target.
- The vectorized symmetry matcher uses bounded temporary arrays.  Its default
  batch size is 262,144 triples, avoiding a cubic unbounded memory allocation.
- No OpenMP kernel was justified: NumPy vectorization removed the dominant
  overhead, and measured thread scaling is flat or negative.
- Absolute cross-platform wall times must not be compared as hardware
  speedups.  Scientific counts and identities agree across the two platforms.

## Recommended manuscript statements

The data support the following limited claims:

1. Symmetry-operation candidate matching and GIC irrep projection were
   reformulated as bounded vectorized NumPy operations and dense BLAS/LAPACK
   algebra while preserving deterministic scientific output.
2. For the 60-atom Ih C60 case, end-to-end construction time on the tested
   macOS ARM64 platform decreased from 21.56 to 4.30 s relative to the clean
   reference benchmark, with unchanged symmetry operations, irreps,
   coordinate coefficients, rank, and Wilson B matrix.
3. Relative to the already optimized global-projector state, C60 improves by
   2.32x end-to-end, while pagodane and ferrocene show no material regression.
4. The implementation is portable across macOS ARM64/Accelerate and Linux
   x86_64/OpenBLAS and has a serial fallback.

The manuscript should **not** claim OpenMP parallelization, multicore strong
scaling, or a new C++ kernel for this work.  The measured benefit is primarily
the removal of Python-level repetition through compiled NumPy and BLAS/LAPACK
operations.
