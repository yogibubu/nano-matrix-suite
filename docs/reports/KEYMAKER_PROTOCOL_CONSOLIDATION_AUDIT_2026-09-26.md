# KEYMAKER protocol consolidation audit — 2026-09-26

## Scope and baseline

This audit covers the current `main` worktree at commit `7786a80dc`, including
all pending local corrections to the scientific tools and the new KEYMAKER
protocol material.  The baseline contained 25 modified tracked files and 48
untracked files.  No pre-existing local change is to be discarded or rewritten
without first being classified by this audit.

The consolidation has four non-negotiable invariants:

1. KEYMAKER is the only user-facing calculation launcher and workflow owner.
2. Scientific decisions remain in the package that owns the operation.
3. A protocol is loadable from an installed package without a source checkout.
4. Protocol identity, version, content hash, dependencies and validation gates
   are recorded in every dispatched calculation.

## Pending-change classification

| Area | Current local material | Classification | Consolidation action |
|---|---|---|---|
| ORACLE/SMITH | selective SOOP generation, cycle handling, serialization and rank tests | scientific correction | retain and validate against the shared coordinate protocol |
| LINK/GFN2/GF | SYCART Hessian workflow, parallel Hessians, sparse GFN2 and GF transformations | scientific correction and performance work | retain; expose only through owner contracts and registered protocols |
| ARCHITECT | diagonal harmonic fit and sparse coupling fit | new scientific capability | complete ownership boundary, package protocols and integrate through the registry |
| ZAFF | solvent library, nonbonded changes and compiled field | runtime/data change | retain code and validated data; classify generated compiled fields separately |
| TRINITY | existing harmonic, curvilinear, anharmonic and variational services | existing capability with incomplete protocol exposure | add explicit KEYMAKER manifests and routes; do not duplicate field construction elsewhere |
| MIFUNE | events, IRC, TS guess/search/validation, PM7 and DMSO/Bordat additions | new workflow capability | audit ownership against LINK/SENTINEL/TRINITY before registration |
| KEYMAKER GUI/CLI | direct ARCHITECT flags and owner-engine adapter | provisional integration | replace repository-relative protocol lookup with the packaged resolver |
| `protocols/` | SOOP, ARCHITECT fitting and DMSO profiles | untracked protocol sources | migrate canonical calculation protocols into packaged resources; retain study profiles as data |
| benchmarks/tools | GFN2 scaling and saccharin fitting utilities | qualification/support | keep outside runtime and exclude from protocol authority |
| tests | new SYCART/GFN2/MIFUNE tests | qualification | retain and bind to canonical protocol identifiers |

## Definitive scientific ownership

| Operation | Scientific owner | Required handoff |
|---|---|---|
| topology, rings, synthons, symmetry, primitive source pool | ORACLE | versioned perception/topology contract |
| SYCART/SONIC construction, rank and serialization | SMITH | certified representation contract |
| optimization, constrained realization, TS search and IRC integration | LINK | stationary-point/path artifacts |
| transferable force-field construction and fitting | ARCHITECT | versioned ZAFF model plus fit ledger |
| analytic evaluation of compiled force fields | ZAFF | energy/gradient/Hessian result |
| harmonic/anharmonic vibrational fields, GF/PED and mode-space transformations | TRINITY | versioned field and spectroscopy artifacts |
| electronic observables derived from advanced QM densities | APOC | typed observable artifact |
| point selection and stochastic structural exploration | SENTINEL | proposals and restartable sampler state |
| molecular dynamics and trajectory/event propagation | MIFUNE | restartable trajectory/event artifacts |
| ensemble reduction and representative selection | CYPHER | cluster/medoid artifacts |
| workflow selection, authorization, dispatch, monitoring and provenance | KEYMAKER | immutable protocol binding and lifecycle ledger |

### Ownership issue requiring correction

The provisional ARCHITECT diagonal fitting implementation states that
coordinate transformation is owned by TRINITY but constructs a primitive
Wilson matrix and transforms the Hessian inside ARCHITECT.  Consolidation must
replace this with a typed TRINITY transformation service or explicitly narrow
TRINITY ownership in a new approved contract.  The former is the selected
direction because it preserves ADR-0020.

## Current protocol-authority fragmentation

The current authority is split across:

- `matrix_core.data.calculation_protocol_atlas_v1.json`;
- `matrix_core.keymaker_protocol` frozen stage constants;
- `matrix_gui.owner_engines.keymaker_pipeline.keymaker_five_menu_protocol()`;
- repository-relative files under `protocols/keymaker`;
- package-specific manifests such as the LINK optimizer and ARCHITECT ZAFF
  build protocol.

The calculation atlas contains 21 protocol classes, 14 KEYMAKER routes and one
execution directive.  It includes generic ARCHITECT and TRINITY protocol
classes, but it does not yet include exact routes for the diagonal/sparse ZAFF
fits or the principal TRINITY field-construction workflows.

## Consolidation gates

1. Every registered protocol resolves uniquely by ID or declared alias.
2. Every owner resolves through the operation registry.
3. Every route references an existing approved protocol.
4. Every dependency references an existing protocol and is acyclic.
5. Protocol resources are included in the `matrix-core` wheel.
6. GUI, CLI and owner-engine dispatch use the same resolver.
7. Repository-relative protocol paths are forbidden at runtime.
8. A protocol hash is included in launch and result provenance.
9. No scientific transformation is implemented in KEYMAKER.
10. Legacy routes are aliases only and cannot silently change scientific
    behavior.

## Planned implementation sequence

1. Add the packaged manifest schema, registry and dependency validator.
2. Migrate the approved SOOP and ARCHITECT fit manifests into package data.
3. Add exact TRINITY harmonic, selective-anharmonic, mode-derivative and
   variational manifests.
4. Bind exact ARCHITECT and TRINITY routes in the calculation atlas.
5. Replace direct filesystem lookup and duplicated protocol validation.
6. Move Hessian/coordinate transformation behind the TRINITY owner boundary.
7. Validate remaining tool corrections against the ownership matrix.
8. Remove only confirmed duplicate or generated material.
9. Run schema, owner, route, packaging, integration and full-suite gates.

## Consolidation outcome

The implementation now has one installable authority in
`matrix_core.data.keymaker_protocols`.  Ten exact protocols cover the shared
SOOP/SONIC contract, the two ARCHITECT fitting stages, four TRINITY field
stages, LINK's immutable parallel SYCART Hessian and MIFUNE connectivity-event
detection, plus the mandatory fixed-solute solution-MD construction.  Every
manifest resolves to an existing owner API and callable,
has an acyclic dependency order, an exact calculation-atlas route and a
content hash exposed by KEYMAKER.

Runtime lookups no longer depend on repository-relative protocol files.  The
old explanatory directories under `protocols/keymaker` contain documentation
only; DMSO metadynamics profiles remain study data and are not calculation
protocol authorities.  `matrix-keymaker --list-protocols` and
`--explain-protocol ID` expose the installed registry and hashes.

The ownership corrections made during consolidation are:

- Cartesian-to-primitive harmonic transformations are a typed TRINITY
  service consumed by ARCHITECT.
- The resident-calculator-to-QFF adapter moved from MATRIX-GFN2 to TRINITY and
  uses the calculator's public energy/gradient API.
- Parallel SYCART displacement and Hessian assembly are exposed by LINK;
  MATRIX-GFN2 remains the declared gradient provider.
- MIFUNE event detection remains separate from LINK transition-state and IRC
  operations.
- ORACLE distinguishes transition-metal coordination from main-group covalent
  valence.  Saturated tetra/hypercoordinate centers use redundant valence
  angles and ring-owned SOOP only; legacy tetracoordinate angular rows are
  exactly re-expressed in the valence-angle pool by SMITH.
- Every non-pure-solvent MD request is compiled through
  `solution-md-fixed-solute-ellipsoid.v1`. ARCHITECT builds a spherical parent
  bath, carves the solute cavity, fixes the solute geometric centre and
  principal-axis pose, deforms solvent centres to the requested ellipsoid and
  clips whole solvent molecules. EPOC owns the signed boundary and MIFUNE
  freezes solute translation and rotation. KEYMAKER revalidates the invariant
  for pre-resolved requests, NVE/NVT/NPT propagation and restart; unconfined,
  spherical or forged solution-MD requests fail closed. Pure-solvent MD is the
  sole exemption.
- A SOOP materialization failure never reactivates legacy U/IMPD coordinates.
  LINK routes the complete affected single-fragment chart through SYCART, while
  the spatial-hybrid workflow retains local mixed SONIC/SYCART recovery for
  component-scoped domains. Historical GDV charts require an explicit archival
  read flag and cannot enter the active default runtime accidentally.

The isolated `matrix-core` wheel contains the schema and all ten manifests;
loading it outside the source checkout reproduces the registry hash.  The
package dependency audit reports no undeclared edges, declared cycles or
import-time cycles.

The first complete post-consolidation run executed 4,945 tests: 4,901 passed
and 44 exposed four coherent compatibility groups. After correcting the SOOP
synthetic-topology gate, the active SOOP-to-SYCART fallback, the 40-package
release inventory and the intentionally regenerated azulene topology golden,
the aggregated 99-test regression gate for every formerly failing area passed.
The subsequent complete suite reached 4,941 passes with four residual test
fixtures still declaring the former 39-package inventory (plus one mock that
did not accept the explicit archival-reader keyword). Those fixtures were
updated to the 40-package contract and the final four-test gate passed 4/4;
`git diff --check` is clean.
