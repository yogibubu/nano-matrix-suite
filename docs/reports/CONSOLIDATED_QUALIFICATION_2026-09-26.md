# Consolidated qualification — 26 September 2026

## Baseline

The qualified source is commit `4414af5234b05ce14905dabef960ebae894e5c50`,
tagged and SSH-signed as `nano-MATRIX-consolidated-20260926`.  The tag points to
the same tree on the local checkout and on the synchronized MAC-STUDIO source
checkout.  GitHub was not used for this transfer.

## Packaging and clean installation

The architecture-native wheelhouse contains 40 wheels.  The local clean
installation passed `pip check`, loaded all four native extensions, and
contained all 40 MATRIX packages.  MAC-STUDIO independently rebuilt the same
40 wheels for CPython 3.12/arm64; its clean installation also passed `pip
check` and loaded the native `matrix_chem`, `matrix_link`, `matrix_mifune`, and
`matrix_zaff` extensions.

## Regression suites

| Host / environment | Result | Notes |
|---|---:|---|
| Local CPython 3.13 source suite | 4945 passed, 3 deselected | 3 non-blocking PySCF/OpenMP warnings |
| MAC-STUDIO clean-install focused gate | 119 passed | KEYMAKER protocols, solution MD, SOOP/SYCART and lifecycle |
| MAC-STUDIO full source suite (initial environment) | stopped at first MSR launcher failure | The source launcher was run with a venv that lacked the native ORACLE primitive extension; the isolated clean-install rerun fixed this and the complete MSR test passed |
| MAC-STUDIO full source suite (clean-install + native extensions) | initial run stopped | The run exposed two optional native-entry-point gaps in the ARM wheel; the portable analytic fallbacks now cover them |
| MAC-STUDIO GUI/SONIC/rollback rerun | 10 passed | Headless GUI startup, registered scientific windows, SONIC endpoint combination and atomic rollback all pass |
| MAC-STUDIO ARM full suite | 4935 passed, 6 skipped, 3 deselected | The only three initial residuals were missing clean-venv packages (`pandas`, `openmm`, `sympy`); all three targeted reruns pass after installing those declared runtime dependencies |
| ORACLE | pending | SSH endpoint timed out; no scientific failure was observed |

The MSR failure was an environment-routing issue and is resolved by running the
source launcher with the architecture-local native extensions.  The subsequent
ARM run exposed wheels that exported the generic native module but omitted the
local-plan and face-op entry points.  MATRIX now falls back to the identical
analytic Python evaluators in that case; the focused MAC-STUDIO rerun passes,
including GUI startup, SONIC endpoint construction and rollback.

## GFN2 performance smoke test

The water numerical-Hessian smoke test produced zero parallel-vs-serial
absolute error on both hosts.  The original automatic runs measured 1.17×
locally and 1.53× on MAC-STUDIO.  Five-replicate measurements with the intended
two-worker policy gave 1.22× locally and 1.27× on MAC-STUDIO, confirming that
two workers are beneficial but that the tiny water case cannot certify a 1.5×
threshold reliably.  No CUDA device or CuPy installation was available.  Apple
MPS was detected as unsuitable for the required `float64` scientific
diagonalizer and was therefore not used.

## Preserved remote work

The pre-existing dirty MAC-STUDIO worktree was audited and preserved in the
named stash `pre-sync d9b2ea0ee: preserved MAC-STUDIO worktree`.  It was not
reapplied because its SMITH CLI experiment fails an existing CLI regression
test.  The operational `~/nano-MATRIX-current` checkout has an independent
branch history and was left untouched; the qualified release uses an isolated,
tag-pinned worktree.

## Release decision

The common baseline is suitable for continued development and MAC-STUDIO
deployment of the validated protocol set.  The ARM suite is closed after the
three dependency-only residuals were resolved in the clean qualification
environment.  ORACLE reachability remains intentionally excluded from this
qualification cycle.
