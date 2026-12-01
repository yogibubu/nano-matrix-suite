# ADR-0020: SENTINEL, LINK and TRINITY ownership

- Status: accepted
- Date: 2026-07-21

## Context

The compatibility package `matrix-trinity` accumulated PES point generation,
electronic evaluation, geometry optimization and vibrational-field code.  The
package boundary no longer represented the scientific tool boundary and made
it unclear who owned scans, transition-state search and anharmonic fields.

## Decision

SENTINEL owns PES point selection.  Its strategies include deterministic
sequential scans, genetic populations and Monte Carlo chains.  It owns ordering,
bounds, RNG state, acceptance/selection and termination, but neither molecular
coordinate realization nor electronic evaluation.

LINK owns the frozen active-variable mapping, SONIC-to-Cartesian realization,
minimum/constrained/transition-state optimization and E/G/H evaluation.  A
relaxed scan is SENTINEL outside and a constrained LINK optimization inside.

TRINITY owns construction and use of molecular vibrational fields: harmonic,
cubic, quartic, curvilinear and grid representations consumed by GF/PED, DVR,
VPT2, VCI and future VSCF.  It may construct the same field from direct QM
derivatives/evaluations or by sampling an ARCHITECT/ZAFF field.

ARCHITECT owns construction of transferable or multiresolution ZAFF force
fields; the resident `matrix-zaff` backend owns their analytic evaluation.
Supplying E/G/H to TRINITY does not make either package the owner of the
derived molecular QFF. This refinement of the runtime boundary is specified by
ADR-0025.

CYPHER owns sampler-neutral ensemble reduction both before and after
optimization. SENTINEL hands it the Pareto archive; CYPHER selects diverse
starts and, after LINK optimization, merges permutation-equivalent stationary
points and applies either a requested minimum count or a relative-energy
window. These two final retention policies are mutually exclusive.

SERAPH is a workflow coordinator, not another scientific engine. It validates
the solvent experiment profile (vacuum or coupled ellipsoidal-CPCM boundary,
registered structural fitness/constraints, and final retention policy),
passes owner-specific requests to SENTINEL, CYPHER, LINK, ZAFF and ARCHITECT,
and records their immutable handoff artifacts. It does not implement a second
sampler, Pareto ranker, clusterer, optimizer, continuum, or cavity builder.

## Contracts

The frozen `matrix.link.sentinel.request/response.v1` envelope remains
unchanged.  Strategy configuration and RNG checkpoints live in SENTINEL state,
because the v1 schemas reject unknown top-level fields.  LINK remains the owner
of `matrix.link.active_variables.v1` and validates every proposed point.
Each active-variable record may carry the corresponding SMITH family,
primitive function, semantic type, atom tuple, periodicity and fragment block.
These are descriptive fields inside the existing variable record, not a new
wire schema. SENTINEL uses them for coordinate-aware priors, operators and
first-run budgets; LINK remains the sole owner of nonlinear realization.

The optimizer, point-evaluation runtime and core--valence correction are
physically implemented in `matrix-link`. Public entry points are
`matrix sentinel run` and `matrix link optimize`; optimizer artifacts use
canonical `matrix.link.*` schemas.

## Consequences

- `matrix-sentinel` is a real runtime package rather than a protocol mock.
- LINK transition-state optimization tracks the uphill mode by eigenvector
  overlap across Hessian updates. Convergence requires an independently
  calculated final Cartesian Hessian, exactly one imaginary vibrational
  frequency and two distinct, minimum-terminated IRC branches by default.
- TRINITY exposes one field-construction interface with direct and ZAFF-backed
  evaluators and records the selected source in provenance.
- Sampling, realization/evaluation and field fitting can be tested separately.
- Genetic, Monte Carlo and molecular-dynamics ensembles converge on CYPHER for
  clustering, medoid selection, Pareto/extreme retention and visualization.
- Optimized ensembles return to CYPHER for permutation-aware minimum
  deduplication and the declared count-or-energy-window retention policy.
- SERAPH profiles compose these owners without changing their scientific
  boundaries.
- KEYMAKER exposes these three exploration engines in parallel and does not
  implement a second clustering stack.
