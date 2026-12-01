# ORACLE geometry-to-topology optimization report

Date: 2026-07-23

## Change

ORACLE now performs a conservative, vectorized distance preperception before
the continuous refinement. The accepted graph remains defined by the original
coordination-dependent connectivity. Full continuous connectivity, Pauling
orders, and sigma/pi/pi-pi matrices are retained as a compact local-pair state
and materialized together on first access.

Additional changes remove repeated radius lookups and Python dictionaries from
the hot path, reuse cached cycle ranks, cache synthon bond descriptors, and use
the symmetric 3x3 eigensolver for ring-plane fitting.

## Benchmark

The existing ORACLE--RDKit benchmark contains 346 geometries: 331 LCB25-PCS2
structures, 11 curated references, and four large polycyclic molecules.
Timings are per molecule and use 15 repetitions after warm-up.

| Scope | Previous ORACLE | Optimized ORACLE | RDKit | ORACLE speedup |
|---|---:|---:|---:|---:|
| Geometry to graph and rings, median | 0.1494 ms | 0.0509 ms | 0.0570 ms | 2.93x |
| Geometry to graph and rings, p95 | 0.2847 ms | 0.0841 ms | 0.1156 ms | 3.39x |
| Fixed graph to rings, median | 0.0147 ms | 0.0101 ms | 0.0195 ms | 1.46x |

ORACLE is now 1.12x faster than RDKit at the geometry-to-rings median, 1.37x
faster at p95, and 1.94x faster for a fixed graph.

The improvement is already present for small systems:

| Atom count | Cases | Previous ORACLE | Optimized ORACLE | Speedup | ORACLE vs RDKit |
|---|---:|---:|---:|---:|---:|
| <=15 | 270 | 0.1383 ms | 0.0477 ms | 2.90x | 1.09x faster |
| 16--30 | 71 | 0.2315 ms | 0.0718 ms | 3.22x | 1.30x faster |
| >80 | 4 | 1.5925 ms | 0.3468 ms | 4.59x | 1.53x faster |

When all five dense continuous matrices are explicitly requested, the median
geometry-to-rings time is 0.1116 ms. Thus the complete eager-equivalent state
is also faster than the previous 0.1494 ms path; graph-only consumers obtain
the larger gain by avoiding unused materialization.

## Invariance

- Curated references: ORACLE 11/11, RDKit 11/11.
- Complete cycle space: ORACLE and RDKit 346/346.
- ORACLE graph, ring sizes, cycle ranks, and benchmark checks before versus
  after optimization: unchanged in 346/346 cases.
- The continuous-state regression reconstructs every lazy matrix with the
  original scalar formulas and checks coordination, connectivity, total
  Pauling order, sigma, pi, and pi-pi components.
