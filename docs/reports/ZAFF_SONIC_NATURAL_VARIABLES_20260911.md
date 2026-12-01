# Direct ZAFF in local SONIC natural variables

## Baseline and order of implementation

The common GFN-FF/LINK/composite baseline is `8be0ee08`, synchronized to
Oracle and Mac Studio after host-local native builds. Both remote hosts
passed the same 112 focused regression tests. The pre-sync Oracle changes
were already incorporated in the commits and retained in a safety stash;
that stash is a backup, not a patch to reapply.

The concurrent composite task subsequently added Gaussian CC-amplitude
reuse (`cbcd0e1e`). Its independently applied remote commits had identical
trees but different hashes. Conservative merges preserve all three commits
and establish the common final checkpoint `561644b8`, with no source-tree
change relative to `cbcd0e1e`. The ZAFF additions below remain uncommitted
and outside that production checkpoint.

Seven additional restart/checkpoint/amplitude tests pass locally and on
Mac Studio; Oracle passes six and fails
`test_gaussian_hessian_seed_prefers_full_precision_checkpoint`. That failure
was reproduced with LINK from `8be0ee08` in isolated scratch and was not
changed here. It is separate from the 112-test GFN-FF/composite selection
and the 28 new ZAFF tests, which passed on Oracle.

1. **Reference contract established.** The physical ZAFF forms, energy
   zero, bond-order switches and mixed ring couplings are preserved. A
   33-test selection covering physical/native kernels, derivatives and
   dissociation passed before the new implementation. These are derivative
   regressions, not a new molecular optimization or timing campaign.
2. **Natural-variable maps implemented.** `matrix_zaff.sonic_variables`
   provides centered inverse-distance, cosine-angle, periodic and regular
   component charts. Eleven tests cover inverse derivatives, chart limits,
   mixed-coordinate Hessian products, and extension with a custom chart.
3. **First direct bonded evaluator implemented.**
   `matrix_zaff.sonic_bonded.DirectSonicBondedRuntime` accumulates E/G/Hv in
   these variables. Scalar physical potentials, fixed-arity coupled terms
   and dissociative flap-ring kernels are supported. Five new tests plus
   the twelve existing flap tests and eleven chart tests pass (28 total).
   This is a local bonded-kernel API, **not yet the complete ZAFF/LINK route**.

All 28 chart/direct-bonded/flap tests also passed on Oracle with one thread,
using an independently rebuilt isolated source snapshot at
`/example/compute-workspace/fast_scratch/zaff-sonic-20260911.RjFoup`. A broader local selection
including unchanged GFN-FF/native/backend regressions passed 71 tests.
These new ZAFF changes are subsequent to the synchronized `8be0ee08`
checkpoint; they are not part of that production commit.

## Variables and exact derivatives

For physical local coordinates q and optimization variables u, the default
maps are `u = 1/r - 1/r0` for a distance and
`u = cos(theta) - cos(theta0)` for a nonlinear angle. A positive optional
scale normalizes each u. Periodic coordinates are centered within a local
branch and must be recentered before reaching its cut. Regular components
(including already nonsingular linear-bend components, flap components,
mixed-family components or quaternion tangent components) may retain an
affine chart. Four unconstrained quaternion components are not a valid
replacement for a rotation chart.

These maps apply **before symmetry mixing**. An inverse distance cannot be
applied to a signed or normalized stretch SALC. Chemical family selection
and typing remain owned by ORACLE/ARCHITECT; this module does not introduce
a second chemical-family atlas or guess the nature of a mixed SONIC.
The `SonicVariable` protocol permits additional maps without modifying the
term accumulator.

No potential is silently replaced by a harmonic function. The physical
energy is exactly `E(q(u))`, including the original switches. With diagonal
`D = dq/du`, the implementation evaluates

```
g_u   = D g_q
H_u v = D [H_q (D v)] + (d²q/du²) * g_q * v
```

The second term is necessary away from a stationary point; omitting it
changes the Hessian and can corrupt optimization. At an equilibrium its
gradient factor vanishes. Cosine-angle inversion is singular at linear
geometries, so that chart rejects them explicitly. A distance step with
`1/r <= 0` is likewise rejected, not clipped into a different energy.

## Direct bonded assembly

`LocalSonicTerm` binds physical coordinate indices to an extensible kernel.
Terms can overlap and mix families. The accumulator never builds a global
B, Cartesian Jacobian or Hessian. Existing scalar radial forms keep their
original energy and derivatives. Small angle/torsion kernels may return a
fixed local block (at most eight coordinates); larger terms must supply a
matrix-free kernel.

The flap-ring potential now exposes a shared E/G/Hv operation using its
existing sparse flap couplings and product-of-bond-switch derivatives.
Neither that operation nor the `FlapSonicKernel` adapter calls the diagnostic
dense ring Hessian. Every defining ring bond remains in the switch product:
breaking any one of them suppresses the entire term, including all mixed
flap contributions. Existing dense derivative interfaces are retained for
reference tests, not removed or redefined.

Tests compare energy with the original physical potential, check directional
energy and gradient differences, and compare Hv with a small independent
reference Hessian. They also prohibit dense ring derivative calls, test
dissociation of each ring bond, and exercise 4096 separate stretch variables
without a global square matrix.

## Steps 4 and 5: sparse coordinates and resident nonbonded kernels

4. **Sparse symmetry/coordinate constraints implemented.**
   `SparseSonicEmbedding.from_smith` reads typed primitive identifiers and
   explicit SMITH coefficients. It constructs `u = u0 + L_active z` in the
   new local-natural coordinate space. For the complete analysis matrix S,
   `L = S.T (S S.T)^-1`; the inverse is calculated only in certified bounded
   connected blocks (at most 32 rows by default). A sparse bipartite graph
   identifies those blocks before forming any Gram matrix. Rank-deficient,
   ill-conditioned or oversized blocks fail closed.

   Selecting active columns **after** constructing the complete dual basis
   keeps inactive coordinates fixed even when S is nonorthogonal. Gradient
   and Hessian products use L.T and L, not the transpose of S as a guessed
   inverse. The caller explicitly selects the retained symmetry species via
   active labels. These are constraints in the new natural-coordinate
   chart, not automatically constraints on Cartesian atoms or on the old
   physical-coordinate SALCs. The map does not by itself certify geometric
   ring closure or Cartesian realizability. Existing dense Taylor-model
   loading is unchanged and is not advertised as a linear-scaling loader.

5. **Shared compiled local nonbonded kernel implemented.**
   `SonicNonbondedRuntime` uses one persistent Verlet list covering both
   Exp-PE and Gaussian penetration ranges. Its C++ kernel evaluates each
   candidate's displacement, distance, inverse distance and direction once,
   then accumulates E/G and optional Hv for both local contributions. Each
   contribution retains its own exact cutoff test at every geometry,
   including cutoff crossings that do not require a Verlet rebuild.

   The existing damped Exp-PE form and atomic geometric/additive mixing
   convention are preserved. Custom synthon pair libraries are not silently
   reduced to that convention. Point Coulomb is evaluated with FMM; absence
   of FMM raises rather than selecting a quadratic backend. The explicit
   `direct_reference` backend is limited to 128 atoms. Both this reference
   and FMM paths have E/G/Hv parity tests against the independent kernels.

   Fixed Gaussian charges are explicitly supplied, never inferred by
   freezing a response calculation. An alternative `external_response`
   branch delegates the **complete** charge E/G/Hv to a supplied operator
   (tested with the existing GFN-FF EEQ model). That branch recomputes charges
   and retains response terms without adding a second Gaussian electrostatic
   energy. It does not claim radial sharing inside the delegated solver or
   certify that solver's scaling. No D3 or bonded ATM term was introduced.

The initial expanded local regression selection passed 76 tests, including
the previous native/GFN-FF/flap tests. New tests check nonorthogonal frozen
coordinates, energy and directional derivatives after symmetry mapping,
1024 disjoint coefficient blocks, fused-kernel parity, cutoff crossings,
FMM/no-fallback policy and the full EEQ-response Hessian product.
The same 76 tests passed on Oracle with one thread and a host-local C++
rebuild in `/example/compute-workspace/fast_scratch/zaff-sonic-next.AqOX8y`. Only this isolated
validation snapshot was updated; no commit or production synchronization
was performed for steps 4 and 5. Performance benchmarking and integration
with LINK's actual inverse geometry map remain subsequent tasks.

## Step 6: geometric inverse and complete LINK objective

Implemented `matrix_zaff.sonic_geometry.SonicGeometryMap` and the public
`matrix_link.ZaffSonicObjective`. The objective joins the existing direct
bonded runtime and Cartesian nonbonded runtime, exposing `evaluate`,
`energy_gradient` and `hessian_vector_product` in active natural SONIC.
It is an opt-in typed-object API, not a replacement of the default LINK
Cartesian calculator protocol, topology loader or command-line dispatcher.

The actual inverse solves

```
S u(x) = S u(x_ref) + active(z)
C (x - x_ref) = 0
```

where `C` is a **constant reference Eckart gauge**. Only at most six rigid
vectors (linear storage) and their 6-by-6 Gram matrix are dense. Inactive
SONIC rows are frozen; all rows together must constitute a complete
independent molecular chart. A definition containing only the active
symmetry species is insufficient to define a unique Cartesian inverse.

The distinction from the coefficient lift in step 4 is essential: with
redundant primitives, `u0 + L z` need not be realizable, particularly for
ring closure. The inverse constrains `S u(x)`, allowing the remaining local
values to follow the reconstructed geometry. Bonded E/G/Hv are evaluated
at those actual local values. With a square independent local basis the
bonded pullback stays entirely in SONIC; with redundant local components
the chain rule uses sparse geometry-compatible actions.

Let `A = [S du/dx; C]` and let `R` inject the active coordinates. The inverse
Jacobian actions are `J v = solve(A, R v)` and
`J.T g = R.T solve(A.T, g)`, using iterative LSMR with explicit residual,
iteration and condition checks. There is no dense inverse, global Hessian,
or sparse direct factorization. Newton realization uses capped atom steps
and backtracking, and fails explicitly on nonconvergence. Iterative extreme
singular-value estimates check the reference and each returned geometry;
they are numerical diagnostics, not a proof of uniform conditioning or
linear scaling. The legacy SMITH backend that internally constructs dense
B rows is explicitly rejected.

For a nonzero Cartesian gradient, the exact Hessian product includes the
inverse-map curvature:

```
lambda = solve(A.T, gx)
Hz v = J.T [Hx Jv - sum_i lambda_i Hessian_x(F_i) Jv]
```

Primitive second derivatives use analytic local AD and sparse contractions;
the derivatives of inverse-distance/cosine charts are also included. A bound
on primitive atom support is checked before local second-order AD allocation;
there is no numerical-gradient Hessian fallback. Large-support primitive
curvature requires a dedicated operator and currently raises. The gauge is
constant, so its second derivative is zero. The complete objective combines
these terms with the bonded and nonbonded Hessian products without assembling
a Cartesian Hessian. Geometry reuse is restricted to exactly equal SONIC
points, never a stale B matrix at a different point.

New tests verify actual inverse coordinates, tangent/adjoint duality,
nonstationary curvature, complete E/G/Hv finite differences, frozen SONIC
rows, an entirely frozen chart, geometric rank deficiency despite independent
coefficient rows, iteration/memory guards, and a closed four-membered ring
with a flap potential, dissociation switches and an extra out-of-plane term.
The full selected regression is **87 passed locally and 87 on Oracle**, with
one thread. The Oracle test snapshot is
`/example/compute-workspace/fast_scratch/zaff-sonic-inverse.49u11S`; it reuses the previously
validated host-native ZAFF extension and includes the new Python map/objective.
No production checkout, commit or synchronization was performed. No molecular timing,
optimization convergence advantage or end-to-end scaling claim follows from
these derivative tests.

Current scope is a finite molecular local chart. Cartesian atom masks,
periodic-cell gauges, automatic chart/topology transitions and production
optimizer dispatch are not inferred or silently enabled. Construction and
condition estimation still require profiling before a performance claim.

Minimal typed-object connection (the caller supplies the established local
terms, natural charts, complete SMITH definition and nonbonded parameters):

```python
from matrix_zaff.sonic_geometry import SonicGeometryMap
from matrix_link import ZaffSonicObjective

geometry = SonicGeometryMap(definition, bonded.variables, embedding)
objective = ZaffSonicObjective(geometry, bonded, nonbonded)
energy, gradient = objective.energy_gradient(active_sonic_values)
product = objective.hessian_vector_product(active_sonic_values, direction)
xyz_bohr = objective.evaluate(active_sonic_values).coordinates_bohr
```

## Remaining implementation points

7. Compile/profile the new dispatch and accumulate kernels as necessary;
   these initial Python APIs are not yet a compiled optimization pipeline.
8. Validate stationary points, topology changes, constraints, hybrid
   higher-level handoff and scaling with complete molecular systems.

The direct bonded evaluator has O(n + sum of local kernel costs) work and
storage. An O(n) bound needs a linear number of bounded-arity terms, or ring
terms with linear support and sparse couplings. This does not prove
linear scaling for the complete force field, coordinate reconstruction,
electrostatics, charge solver or optimizer. No speedup or iteration reduction
is claimed for the new ZAFF route until those integrations are benchmarked.

The intended routing remains ZAFF/SONIC directly when a suitable topology
is available, with no obligatory GFN-FF preoptimization. GFN-FF remains the
SYCART standard during the transition; uncertain topology requires the
TBLite/SYCART stage rather than a topology-dependent force field.
