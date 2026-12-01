# LINK large-molecule optimizer v1

Status: implementation specification written before production-code changes.

## Scope and invariants

The feature is restricted to minimum optimization in a frozen, exact-rank
SONIC chart. ORACLE still owns molecular-state perception, SMITH still owns
the chart, LINK still owns optimization and electronic-state transport, and
all calculators/backends retain the Cartesian energy/gradient contract.

At the same Cartesian point every step-model path must expose the same energy
and Cartesian gradient. Active dimension, declared symmetry, chart epoch and
coordinate-family identity cannot change implicitly. Every accepted proposal
must be finite, realizable by the authoritative nonlinear SONIC map and a
descent step before the ordinary trust/energy gate is applied.

## Runtime API

`OptimizerSettings` gains the following conservative options:

- `step_model`: `dense_rfo` (default), `lbfgs`, or `auto`;
- `lbfgs_history`: maximum accepted secant pairs, default 12;
- `lbfgs_min_active_coordinates`: auto-selection rank gate, default 512;
- `lbfgs_dense_memory_limit_mb`: auto-selection estimated dense working-set
  gate, default 256 MiB;
- `optimizer_checkpoint_interval`: accepted steps between atomic checkpoints,
  default 1;
- `fixed_atoms`: existing zero-based core API, exposed by CLI/Keymaker as
  explicit one-based atom indices.

`auto` selects L-BFGS only when all gates pass: minimum task, analytic
Cartesian gradient, joint coordinate schedule, active rank at least the
configured threshold, and the estimated dense step-model working set at least
the configured memory limit. Thus selection never depends on total atom count
alone. An explicit `lbfgs` request fails closed when its mathematical gates do
not hold; automatic selection falls back to dense RFO and records the reason.

## L-BFGS state and safeguards

The optimizer stores at most `m` pairs `(s_k, y_k)` in the current chart epoch.
The standard two-loop recursion applies an initial scalar inverse-curvature
scale from the newest valid pair. A pair is retained only when all values are
finite and `s^T y` is positive above a scale-aware curvature floor. History is
cleared on chart-epoch or electronic-accuracy transitions.

The proposed direction must satisfy `g^T p < 0`. Otherwise LINK uses a
preconditioned steepest-descent fallback for that step and records it. The
existing nonlinear Cartesian trust enforcement, geometry validation, first
step line search, backend evaluation, acceptance and convergence tests remain
authoritative.

The limited-memory path never constructs, updates, diagonalizes or serializes
an optimizer Hessian. A final exact Hessian remains an independent explicit
request and does not become part of the step model.

## Restart schema

`optimizer_checkpoint.json` is written atomically after each configured
accepted-step interval and after an electronic evaluation. It records protocol
and chart identities, next iteration, accepted `q`, Cartesian geometry,
gradient, trust radius, previous energy/displacement, L-BFGS pairs, GDIIS
accepted-point history when dense RFO is active, chart epoch, active/frozen
selection, counters and the accepted electronic restart provenance.

Resume validates protocol hash, input/chart identity, settings affecting the
step sequence, array shapes and finiteness. The accepted evaluation must also
exist in the persistent evaluation cache. Any mismatch fails closed instead
of silently starting a different trajectory.

## Frozen regions

Frozen atoms are explicit and one-based at user interfaces. LINK converts them
once to the existing zero-based Cartesian projector contract. A request is
rejected if it removes rank from the selected SONIC task subspace. No atom or
coordinate is frozen from molecule identity or an implicit distance heuristic.

## Certified bordered direct sum

SMITH protocol `matrix.smith.sparse_b_direct_sum.v1` fingerprints the complete
canonical sparse Wilson operator (dimensions, support and stored IEEE-754
values) and derives connected row/Cartesian-column components without a
numerical orthogonality threshold. Typed-ONIC `RELATIVE_POSE` rows are an
explicit separator: substrate and adsorbate internal rows form disjoint leaf
components, while the quaternion/translation rows form the border. This
certifies an exact block-arrowhead Gram matrix.

LINK verifies the certificate against every evaluated matrix and equilibrates
rows exactly as in the established path.  For charts of at least 512 rows it
does not materialize either the Cartesian-from-internal map or the Wilson
displacement metric.  Instead it stores the Wilson operator in CSR form, fixes
a deterministic five- or six-coordinate rigid gauge, factors the resulting
sparse square section, and projects away the at-most-six rigid modes to recover
the unique minimum-norm Cartesian solution.  Transpose-map and metric actions
reuse the same sparse factor.  Fixed-Cartesian-column cases retain a sparse
LSMR path.

For bounded-degree local molecular charts, SMITH partitions represented
Wilson support in deterministic 64-atom tiles.  Every row crossing a tile is
an explicit separator, so the bordered decomposition is exact by construction
rather than inferred from a numerical threshold.  The large-chart rank gate
uses structural matching followed by a SuperLU pivot certificate on a
rigid-gauge-fixed sparse section.  Dense singular spectra are neither formed
nor claimed for this path.

At fixed L-BFGS history, the linear-scaling contract covers ORACLE neighbor
screening and primitive CSR storage, SMITH sparse selection, evaluation and
certification, and LINK map, transpose-map and metric actions for
bounded-density local charts.  It does not change the asymptotic cost of an
attached electronic or classical calculator.

## DL-FIND principles adopted and rejected

Adopted: coordinate/optimizer/backend modularity, bounded L-BFGS history,
restart after expensive evaluations, explicit frozen degrees of freedom and
separate timing of optimizer and electronic work. Not adopted: HDLC coordinate
replacement, Cartesian fragment coordinates, static task-farm scheduling, NEB,
dimer, transition-state or conical-intersection machinery. The source is
Kastner et al., J. Phys. Chem. A 2009, DOI 10.1021/jp9028968.
