# ORACLE/SMITH local consolidation — 2026-09-12

Scope: active nano-MATRIX source on the laptop. No remote changes, commits,
or replacement of historical standalone source trees in this maintenance pass.

## Contact support construction

The old contact frame searched the complete fragment and the linear-bend
gauge searched the complete molecule. Repeating these operations for a number
of contacts proportional to system size produced quadratic work.

The new shared ORACLE/SMITH frame explores at most three covalent edges from
the endpoint. Fragment membership sets and adjacency are built once per pool.
Linear-bend reference candidates belong only to the two local frames (at most
six atoms). There is no global rescue search. If the local geometry is
degenerate, the existing linear-bend convention and downstream rank checks
remain in force; a remote atom cannot silently change the chart.

The three-edge neighborhood retains terminal substituents needed by the
formic-acid/ammonia/water symmetry regression; a two-edge neighborhood changed
its family quotas and was rejected. No family/rank test was relaxed.
New contact provenance is tagged `@2:LOCAL_RADIUS3`.

For bounded atomic coordination and a contact list of size O(N), this support
construction has O(N) time and storage. This statement does **not** certify
contact discovery, all symmetry algorithms, or the complete optimizer as O(N).
A dense all-pairs contact input is not linear-sized input. Dense reference
solvers elsewhere have not been removed under the guise of cleanup.

## Frozen native plans

SMITH caches only the immutable arrays describing the C++ primitive plan,
with an eight-entry LRU bound and read-only arrays. Geometry-dependent values
and Wilson rows are always recalculated. Primitive records, ring coefficients,
explicit fragment gauges, and (for implicit frames) reference geometry key the
plan. Current coordinates are validated on every call, including cache hits.
Warm and cold work remain linear in the number of local primitive terms.

The handoff now rejects duplicate primitive identifiers and references to
undefined primitives. Three unreferenced private helpers and three stale
imports were removed; callable legacy import/export and reference paths remain.

## Microbenchmarks

Laptop, one OpenBLAS/OpenMP thread; these are **not** complete geometry
optimization timings. Reproduce with:

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
PYTHONPATH=$(printf '%s:' packages/*/src) \
/example/local-workspace/.venvs/matrix/bin/python \
benchmarks/smith/benchmark_contact_and_native_plans.py
```

Contact supports for a chain of predeclared water-fragment contacts, including
lookup construction, median of five runs:

| Atoms | Contacts | Generated primitives | Seconds |
| ---: | ---: | ---: | ---: |
| 300 | 99 | 4,752 | 0.02189 |
| 1,500 | 499 | 23,952 | 0.11163 |
| 7,500 | 2,499 | 119,952 | 0.56029 |

A 25-fold atom increase costs 25.6-fold time. The original global search
required 0.721 and 17.332 seconds for the first two sizes (median of three).
The new local definition is intentionally independent of remote geometry;
general molecule-by-molecule equality with that global gauge is not claimed.

Repeated SMITH native CSR evaluations for a bond chain, median of nine runs:

| Primitives | Before plan reuse (s) | After plan reuse (s) |
| ---: | ---: | ---: |
| 100 | 0.000190 | 0.000108 |
| 1,000 | 0.001804 | 0.000958 |
| 10,000 | 0.019145 | 0.009738 |

## Cleanup and release boundary

Twenty-five ignored cache/build directories were moved to the macOS Trash,
with a `RESTORE.json` source/destination map. No scientific data, reference
corpora, installed native libraries, or editable-install metadata were removed.
Historical standalone sources are preserved rather than partially overwritten.

New regression tests cover plan invalidation, geometry reevaluation, local
reference candidates, fixed graph traversal count for 20/2,000-atom fragments,
remote-atom independence, and fail-closed handoff validation. The existing
ORACLE/SMITH/LINK numerical regressions remain the acceptance gate. A definitive
release still needs separate end-to-end large-system qualification: these
microbenchmarks alone cannot certify all of ORACLE and SMITH as linear-scaling.

Final local regression: **1,525 passed, 1 skipped** in 147.12 seconds. The
optional JSON-schema check is skipped because `jsonschema` is not installed.
The contact handoff and new consolidation tests were also rerun after updating
contact provenance: **23 passed**. No test tolerance or expected family quota
was relaxed. Ruff unused-import/redefinition/local checks and `git diff --check`
are clean.
