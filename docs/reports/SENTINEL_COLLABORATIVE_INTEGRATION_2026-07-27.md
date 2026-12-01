# SENTINEL collaborative GA integration

Date: 2026-07-27

## Source and scope

The comparison used Federico Lazzari's collaborative
`Fiorderico/SENTINEL` repository at commit
`781ea9f7fc2a0beb3bc404ddd3cc21f5148005ac` (`Add coordinate-aware search
presets`). The collaborator authorized direct reuse. Source comments and the
`matrix-sentinel` README retain attribution.

The standalone package was not vendored. Its useful search policies were
rewritten against the resident MATRIX contracts, avoiding a second molecule,
coordinate, backend, archive or clustering stack.

## Functional mapping

| Collaborative feature | MATRIX integration |
|---|---|
| Acyclic torsions and SMITH ring coordinates | LINK remains the sole nonlinear realizer; SENTINEL consumes the frozen active-variable/SONIC map. |
| Coordinate-aware presets | `matrix_sentinel.genetic` classifies torsion, ring and complete fragment-pose families from SMITH metadata. |
| Random, Latin-hypercube, scan and maximin initialization | Existing explicit/grid/low-discrepancy paths retained; reusable Latin-hypercube and mixed-metric maximin kernels added. |
| Circular and bounded simulated-binary crossover | Generalized from degree chromosomes to arbitrary physical bounds and units. |
| Oscillating mutation/crossover pressure | Added as a restartable counter-phase schedule. |
| NSGA-II and multiple objectives | Existing MATRIX feature/observable objectives retained and combined with strict elitist parent-plus-offspring environmental selection. |
| Islands and migration | Independent island populations with deterministic synchronous ring migration and complete checkpoint state. |
| Evaluated archive and duplicate provenance | In-memory unique genotype archive complements the existing persistent Cartesian/objective archive. |
| Early stopping | Joint objective-stagnation and mixed-coordinate diversity criterion with a recorded stop reason. |
| Parallel evaluation | New offspring alone form LINK batches; LINK evaluates those batches concurrently. Elites are not recalculated. |
| Torsional, mixed and pose-aware analysis | Unified in CYPHER through bounded, circular and sign-invariant SO(3) embeddings and scalable subset/expand/merge clustering. |
| Pareto-aware final selection | CYPHER retains cluster medoids, all objective extrema and a geometry/energy-diverse Pareto subset. |
| Final xTB optimization | Existing `matrix_sentinel.refinement` remains the single refinement implementation. |
| Standalone launcher/TUI | Replaced by the KEYMAKER Exploration window, with GA, Monte Carlo and molecular dynamics presented in parallel. |
| Search features | Promoted to one named collective-variable contract: Pareto objectives in GA, explicit bias potentials in MC, and analytic umbrella/metadynamics coordinates in MD. |

## Generalizations and robustness changes

- SMITH family, primitive function, semantic type, atoms, periodicity and mode
  now travel as optional fields inside the existing LINK active-variable
  record. The v1 envelope and digest semantics are unchanged.
- Periodic variables are wrapped in their declared physical interval; bounded
  variables are reflected to avoid probability mass accumulating at a clipped
  boundary.
- Complete SMITH `FROT` triplets are sampled with the Haar measure on SO(3),
  crossed over by shortest-arc quaternion SLERP and mutated by rotational
  composition. Their three exponential-map components are never declared
  independently periodic.
- Complete rotation-vector blocks are embedded in CYPHER as quaternion outer
  products. This is invariant to the `q`/`-q` quaternion representation.
- Checkpoints preserve parents, pending children, Pareto state, archive,
  migration events, random-number state and early-stop counters. The
  unevaluated initial best is serialized as JSON `null`, never nonstandard
  infinity.
- Default offspring replace only the non-elite fraction. This converts retained
  parent fitness into fewer electronic evaluations while explicit
  `offspring_size` remains available.
- KEYMAKER reads only compact `.npz` arrays with pickle disabled and delegates
  all clustering to CYPHER.
- `matrix-chem` owns sampler-independent CV values and analytic Cartesian
  derivatives. SENTINEL records physical and bias energies separately;
  MIFUNE adds analytic umbrella forces and restartable well-tempered Gaussian
  hills without finite-difference derivatives.
- Metadynamics hills are deposited at completed MD steps. Their centres,
  tempered heights and periodic minimum-image contract are checkpointed.

## Validation

- Focused SENTINEL/LINK/CYPHER/KEYMAKER suite after the final performance and
  SO(3) adjustments: 209 passed, 4 skipped.
- Complete monorepo suite before that default-only adjustment: 1660 passed,
  80 skipped, with no failure. The final adjustment was then covered by the
  focused integration suite.
- The KEYMAKER Exploration window was exercised in the running local
  application. GA/MC/MD switching and the coordinate-aware cost preview worked;
  a title/description overlap found during visual inspection was corrected.
