# Second exact full-response optimization

User request: optimize the running spectrum code further. Preserve the full
response space, original operator, damping, convergence gates and checkpoints.

Reuse review before implementation: registered TRINITY `electronic-spectrum`
already provides `qualify` mode, which compares three exact cached products
with retained original-operator pairs. `matrix_pyscf.full_response` delegates
all J/GGA and A/B exchange contractions to `df_tda`; `native_df_exchange` and
`_df_response_native.cpp` already supply auxiliary-parallel BLAS for A exchange.
B exchange still uses repeated NumPy batched products inside Python auxiliary
and vector loops. Searches of the CLI, response/native owners, tests,
benchmarks and engines found no native implementation of that crossed OV
contraction. The existing native GEMM/thread-buffer machinery is the owner
to extend, rather than adding a second response solver or standalone driver.

First add optional component timings to the same full-response owner and
expose them in the existing qualification result. Preserve and measure the
current implementation before changing its contraction path. Only retain a
candidate supported by independent full-ERI tests, existing original-kernel
tests and actual retained-system timing/accuracy comparisons on Oracle.

The reference profile identifies complete MO-grid GGA contraction as the next
largest cost: 112.70 s of 203.56 s across three products, versus 64.26 s for
B exchange. Further reuse review: `mo_xc.GGAOrbitalGridResponse.apply` already
owns exact independent quadrature blocks and `gga_mo_action` reusable buffers.
No parallel block execution was found in the existing response owners or
numerics/core execution helpers. Reuse these exact blocks with bounded Python
worker threads and one BLAS thread per worker, retaining original block-order
reduction and per-worker scratch. The serial path remains the default; the
parallel execution path is explicitly selected only for qualification and,
if demonstrably faster, this production request. No grid points are removed.

Qualification before production: 53 tests pass on Oracle, including full
CAM-B3LYP X/Y against native PySCF with complex amplitudes, independent full
ERI crossed-exchange contractions for four rectangular shapes and three
thread counts, immutable read-only caches, and serial/parallel GGA blocks
against the complete unsplit grid. The original serial GGA path remains
unchanged in its block arithmetic and is the default. Parallel GGA bounds
pending work to the requested worker count, keeps thread-local reusable
buffers, uses one BLAS thread per worker, and reduces in original block order.

The reference qualification completes three unchanged retained-vector checks
in 69.61, 66.12 and 67.83 seconds. The B-only intermediate check on the first
same vector takes 55.95 seconds with relative difference 6.79e-14. This
intermediate timing run was stopped after that check to avoid redundant
validation: the combined candidate receives all three original-product
checks separately. No B-only complete qualification is claimed.

Compilation uses the existing `packages/matrix-pyscf/setup.py` on Oracle:
`python setup.py build_ext --build-lib <isolated-build-directory>`. The new
extension replaces only the isolated runtime extension by atomic rename;
existing mapped binaries remain intact. The preceding extension, contraction
sources, request, block reports and all original actions are preserved. The
default installed release is not modified. Scientific execution and timing
remain inside the registered TRINITY tool; no independent scientific driver
is created.

Combined production-size qualification passes all three unchanged original
product controls. Times are 17.50, 18.02 and 15.52 seconds versus 69.61,
66.12 and 67.83 seconds for the reference: 3.99 times faster over the three
matched products with the same 16-thread budget. Maximum relative error is
6.79e-14; the two previously cached native-equivalent products differ by
2.40e-17 and 4.64e-17. Across these controls, GGA time falls from 112.70 to
17.95 seconds and B exchange from 64.26 to 10.63 seconds. These are measured
timings on the shared host, not a guarantee of every production wall time.
See `profile-original-result.json` and `profile-grid-result.json`.

Production resumes using the same output/actions and physical request, from
75 saved products. The new request enables component timing; launch selects
`MATRIX_PYSCF_DF_CROSSED_CONTRACTION=compiled` and
`MATRIX_PYSCF_GGA_GRID_CONTRACTION=parallel`. The original kernel controls,
1e-5/1e-6 thresholds, 600-product budget and independent final native checks
are unchanged. Both the preceding source/runtime and original block reports
remain available. The final spectrum has not yet been claimed converged.
