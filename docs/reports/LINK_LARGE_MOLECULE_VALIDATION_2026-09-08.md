# LINK large-molecule optimizer validation

Date: 2026-09-08

## Delivered increment

LINK now has an optional bounded-memory L-BFGS minimum step model while the
existing dense RFO path remains the default. Selection is based on declared
mathematical properties (task, derivative source, chart lifecycle, active
rank, and estimated dense working set), never on atom count alone. Explicit
L-BFGS requests fail closed when a gate is not satisfied; automatic selection
falls back to dense RFO and records its reason.

The implementation retains the authoritative nonlinear SONIC realization,
Cartesian trust region, backend energy/Cartesian-gradient boundary, accepted
electronic-state transport, and convergence checks. It adds bounded secant
history with curvature/descent safeguards, atomic restart state, fixed-atom
plumbing, step-level timing/RSS telemetry, CLI and Keymaker controls, and the
same core in LINK-standalone. Protocol version 2.36.0 records the new contract.

## Verification

The focused nano-MATRIX regression command covered the new L-BFGS primitives,
the complete optimizer unit module, a physical SONIC/backend integration,
initialization and protocol manifests, Keymaker local/remote command
construction, and GUI actions:

```text
266 passed in 15.64 s
```

The final sparse ORACLE--SMITH--LINK focused suite reports:

```text
162 passed in 11.19 s
ruff: all checks passed
git diff --check: clean
```

The new tests exercise the two-loop result against explicit inverse-BFGS,
bounded history, curvature rejection, active masks, descent fallback, chart
and electronic-tier resets, strict JSON replay, property-gated dispatch,
optimization/restart replay, and a SONIC optimization through the external
Cartesian backend boundary. No real electronic-structure job was launched:
the integration uses an explicitly authorized synthetic evaluator.

The SMITH certificate, typed-ONIC block-arrowhead inverse, M13--NH3
equivalence, fixed-atom behavior, protocol manifests, and surrounding ONIC
regressions add the following focused result:

```text
76 passed in 3.80 s
ruff: all changed certificate/consumer files passed
git diff --check: clean
```

The mirrored standalone implementation and its large-molecule, certificate,
and limited-memory tests report:

```text
15 passed in 1.37 s
ruff: all changed certificate/consumer files passed
git diff --check: clean
```

The standalone all-tests run reports 24 passes and one excited-state-tracking
failure outside the coordinate-scaling increment. The nano-MATRIX all-tests
run likewise contains failures in pre-existing capability-registry,
historical dense-integration, and frozen-corpus areas; none is counted as
validation of this feature. They should be reconciled as separate baseline
tasks rather than hidden in the large-molecule change.

## Measured kernel comparison

Fresh-process Apple M3 Pro measurements (Python 3.13.11, NumPy 2.3.5) give:

| Active coordinates | Dense component time | Dense peak RSS | L-BFGS direction | Exact secant storage |
|---:|---:|---:|---:|---:|
| 1,536 | 0.7136 s | 275.6 MiB | 0.000150 s | 0.281 MiB |
| 3,072 | 6.5143 s | 946.0 MiB | 0.000175 s | 0.5625 MiB |
| 16,384 | not run | not run | 0.000391 s | 3.000 MiB |

The L-BFGS result establishes O(mn) storage and work for a fixed history `m`
in the step-model kernel. SMITH now certifies the exact bordered direct sum of
typed-ONIC sparse Wilson rows, with relative-pose rows as the separator, and
LINK's block-arrowhead solve agrees with the prior global pseudoinverse to
below `5e-15` on both M13--NH3 coordinate realizations (also with one fixed
atom). The certificate is invalidated by any represented matrix-value change.
The subsequent large-chart implementation removes the remaining dense-output
limitation: Cartesian-map and Wilson-metric applications are sparse operator
actions and are never materialized as global arrays.

## End-to-end sparse coordinate-pipeline measurement

The fresh-process benchmark `benchmark_sparse_coordinate_pipeline.py` follows
a bounded-degree covalent series through ORACLE topology and CSR primitives,
SMITH exact-rank selection, natural-block evaluation and exact direct-sum
certification, and LINK sparse inverse/map/metric actions. No calculator call
is included.

| Atoms | Active coordinates | Total coordinate time | Wilson nnz | Inverse stored values | Peak RSS |
|---:|---:|---:|---:|---:|---:|
| 256 | 762 | 0.271 s | 6,852 | 21,384 | 92.0 MiB |
| 512 | 1,530 | 0.526 s | 13,764 | 44,659 | 99.0 MiB |
| 1,024 | 3,066 | 1.041 s | 27,588 | 84,608 | 110.3 MiB |
| 2,048 | 6,138 | 2.099 s | 55,236 | 167,152 | 140.1 MiB |
| 4,096 | 12,282 | 4.408 s | 110,532 | 349,631 | 207.7 MiB |

Log--log exponents over 256--4096 atoms are 1.004 for total coordinate time,
1.003 for Wilson nonzeros, and 0.997 for inverse storage. The maximum
right-inverse residual is `2.92e-16`. These data support end-to-end linear
scaling of the coordinate infrastructure for bounded-density local charts,
but make no scaling claim for xTB, FF, MM, or any other calculator.

ORACLE now uses spatial-region neighbor screening by default for large
molecules; GPU all-pairs screening is explicit opt-in. Its graph-bridge search
is iterative and linear-time, local linear-bend references use bounded graph
neighborhoods, primitive Wilson rows are CSR, and large geometry-identity
checks use a rigid-alignment certified bound instead of two dense pair-distance
matrices.

## Scientific and manuscript gate

The evidence supports two distinct statements. Bounded L-BFGS removes the
dense Hessian eigensolve and quadratic Hessian storage at fixed history, and
the complete calculator-independent ORACLE--SMITH--LINK coordinate pipeline
shows linear time and storage over 256--4096 atoms for bounded-degree local
charts. Production throughput and chemical robustness on real potential-energy
surfaces still require the planned xTB, defined-FF, and new-MM campaigns.

The LINK_FAST draft and Supporting Information now state this exact but narrow
result. A publishable follow-up should add a pre-authorized growing-molecule
campaign on both mac-studio and Oracle, report
wall time split by coordinate construction/step model/electronic work, peak
RSS, accepted/rejected steps, final Cartesian-gradient agreement, symmetry,
active rank, restart replay, and comparison with dense RFO wherever feasible.
The manuscript may claim end-to-end linear scaling for the coordinate
infrastructure while keeping calculator scaling and chemical validation
explicitly separate.
