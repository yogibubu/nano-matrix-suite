# ZAFF runtime optimization report

## Invariants

All accelerated paths preserve the Python/NumPy implementation, float64
evaluation, topology-free all-pair field, analytic derivatives, and explicit
energy, energy-plus-gradient, and Hessian-vector tiers. No QEq/SQE channel is
discarded. Backend selection remains fail-safe through
`MATRIX_NUMERICAL_BACKEND`.

## Persistent FMM local corrections

Profiling the original persistent FMM path showed that Gaussian penetration
and Python filtering of the Verlet list dominated FMM3D itself. The compiled
extension now accepts persistent candidates and applies pair-specific
Gaussian significance internally. At 2048 atoms, the complete FMM
energy-plus-gradient evaluation decreased from 0.528 s to 0.0246 s, a 21-fold
speedup. At 1024 atoms the speedup was about 23-fold.

The same kernel supplies Gaussian correction energy, gradient,
Hessian-vector products, and charge-response potentials. This last operation
prevents every QEq/SQE GMRES matrix-vector product from returning to Python.

## Variational QEq/SQE response

The original all-site-pair channel contract is retained. Its incidence matrix
is exact and sparse, with two nonzero entries per channel. For highly
redundant channel sets, an exact Schur transformation solves for site charge
increments and reconstructs all channel flows analytically. The original
flow-space PCG remains selectable as a reference.

Tests compare energy, site charges, every flow, analytic gradient, and relaxed
Hessian-vector products between the two formulations. The default automatic
selection uses site space when the number of channels exceeds four times the
number of sites.

## Exp-PE and transferable seed runtime

The rationally damped Exp-PE field and Morse stretching field now have
compiled kernels for all three derivative tiers. On a displaced 64-water,
192-atom seed model:

| Tier | Python/flow | Compiled/auto | Speedup |
|---|---:|---:|---:|
| Energy | 0.1530 s | 0.0270 s | 5.7x |
| Energy + gradient | 0.4569 s | 0.0817 s | 5.6x |
| Hessian-vector | 1.1157 s | 0.2395 s | 4.7x |

At 128 waters (384 sites and 73,536 topology-free flow channels), compiling
the Gaussian response potential reduced energy from 1.13 s to 0.35 s,
energy-plus-gradient from 1.43 s to 0.64 s, and Hessian-vector from 2.92 s to
1.46 s on the current Apple ARM64 host.

The repeated-geometry runtime now keeps channel endpoint/radius/exponent
arrays, hardnesses, biases, reference charges, backend policy, electrostatic
operator, and both Verlet lists resident. Channel gradient and
Hessian-vector accumulation is vectorized. The electrostatic operator also
has a persistent analytic Hessian-vector tier. A directional second-order
jet applies primitive-coordinate Hessians directly, avoiding materialization
of every primitive Hessian.

With these additional changes, including compiled Morse stretches, the same
64-water benchmark reaches 0.00537 s for energy, 0.00969 s for energy plus
gradient, and 0.02605 s for a Hessian-vector product. Relative to the
original Python/flow timings this is approximately 28.5x, 47x, and 43x
faster, respectively. At 128 waters the
corresponding timings are 0.272 s, 0.361 s, and 0.753 s; the remaining cost is
predominantly the exact topology-free response problem rather than local
nonbonded or coordinate bookkeeping.

Resident GAFF bond, angle, and nonbonded indices also eliminated repeated
full-table scans. Construction of the representative 16-water seed model
fell from approximately 1.67 s to 0.18 s without changing selected donor
parameters.

## Local valence and implicit complete-graph response

Profiling 382 bond-order-damped bends and 381 bond-order-damped torsions on
the Apple ARM64 host separated internal forms, Cartesian gradients, and
analytic Hessian-vector products. The combined Python E+G path required
0.0773 s and the Hessian-vector path 0.2223 s. A portable C++17 directional
jet now evaluates the complete Cartesian support, including radial/angular
and radial/torsional coupling, in 0.000388 s and 0.000405 s respectively:
approximately 199x and 549x faster on this workload. The Python path remains
the selectable parity reference.

Transferable QEq/SQE artifacts no longer serialize one record per site pair.
Per-site response lengths and van der Waals radii generate the same hardness,
switch and reference bias rules in bounded chunks. Exact variational
elimination produces a matrix-free site-space operator; energy, gradient and
relaxed Hessian-vector products agree with the explicit flow formulation.
Persistent auxiliary arrays now scale linearly. For 32, 64 and 128 sites the
stored arrays occupy 2.5, 5.0 and 10.0 KiB, whereas even a minimal six-array
packed explicit representation would require 23.3, 94.5 and 381.0 KiB.

## Validation status

Focused ZAFF, charge-response, CPCM, dynamic-nonbonded, and backend tests:

```text
130 passed, 14 skipped, 6 known warnings
```

The complete macOS ARM64 regression after this tranche produced:

```text
1589 passed, 71 skipped, 8 known warnings
```

An isolated CPython 3.13 wheel was also built and installed on Apple ARM64.
The installed wheel contains the compiled `matrix_zaff._zaff_native`
extension, excludes the C++ source, reports float64/Clang/ARM64 build
metadata correctly, and passed independent Exp-PE and Gaussian-response
smoke evaluations outside the source tree.

Linux x86-64 and CUDA validation remain assigned to ORACLE.
