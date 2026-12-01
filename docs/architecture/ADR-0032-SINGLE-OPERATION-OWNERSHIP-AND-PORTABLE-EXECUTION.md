# ADR-0032: Single operation ownership and portable execution

## Status

Accepted for the MATRIX migration.

## Decision

Every operation has exactly one canonical owner module and one canonical
public API. Keymaker, the CLI, the GUI, developer tools and remote runners call
that API; they do not reproduce the operation. Alternative numerical backends
may implement a declared backend protocol, but they must preserve the same
inputs, outputs, units, schemas and scientific tolerances.

Machine differences are represented as capability data. Scientific modules
must not branch on host names, absolute paths or personal environments.
Operating-system, architecture, accelerator and QM-program constraints are
declared in contracts and evaluated by the shared scheduler.

## Canonical ownership

| Operation | Sole owner | Canonical surface | Explicit boundary |
|---|---|---|---|
| Environment, paths and configuration | `matrix-core` | `matrix_core.environment` | No package reads a second private host profile. |
| Host inspection and qualification | `matrix-core` | `matrix_core.host_capabilities` | Inspection reports facts; it does not choose scientific methods. |
| Availability and execution routing | `matrix-core` | `matrix_core.availability` and scheduler API | GUI and CLI present routing decisions but never reimplement them. |
| Workflow contracts and state | `matrix-core` | `matrix_core.workflow` | Keymaker orchestrates these contracts; it does not own scientific kernels. |
| Terminal command parsing | `matrix-cli` | `matrix_cli` entry points | Commands delegate to owner APIs. |
| Keymaker and desktop presentation | `matrix-gui` | `matrix_gui` entry points | UI, approval and presentation only; no duplicated chemistry or scheduling policy. |
| Structure/name/SMILES import and Cartesian seeding | `matrix-switch` | `matrix_switch` public API | Other packages consume the normalized geometry contract. |
| Perception, topology, symmetry, synthons and primitive source | `matrix-oracle` | `matrix_oracle` public API | `matrix-chem` is its shared implementation engine, not a second public owner. |
| Shared molecular data structures and algorithms | `matrix-chem` | `matrix_chem` internal/public support API | It must not expose a competing ORACLE workflow. |
| Electronic population analysis | `matrix-apoc` | `matrix_apoc.analyze_source` | QM adapters expose normalized density/orbitals; they do not calculate APOC observables. |
| Fragmentation and fragment assembly | `matrix-fragments` | `matrix_fragments` public API | ORACLE supplies perception; LINK consumes assembled structures. |
| QM result/resource/provider contract | `matrix-qm` | `matrix_qm` protocols and resource selection | No GUI or workflow keeps an independent backend table. |
| Gaussian format and execution adapter | `matrix-gaussian` | `matrix_gaussian` adapter API | Provider-specific serialization/parsing only. |
| Molpro format and execution adapter | `matrix-molpro` | `matrix_molpro` adapter API | Provider-specific serialization/parsing only. |
| MRCC format and execution adapter | `matrix-mrcc` | `matrix_mrcc` adapter API | Provider-specific serialization/parsing only. |
| ORCA format and execution adapter | `matrix-orca` | `matrix_orca` adapter API | Provider-specific serialization/parsing only. |
| CFOUR format and execution adapter | `matrix-cfour` | `matrix_cfour` adapter API | Provider-specific serialization/parsing only. |
| xTB format and execution adapter | `matrix-xtb` | `matrix_xtb` adapter API | Provider-specific serialization/parsing only. |
| PySCF format and execution adapter | `matrix-pyscf` | `matrix_pyscf` adapter API | Provider-specific serialization/parsing only. |
| eT format and execution adapter | `matrix-et` | `matrix_et` adapter API | Provider-specific serialization/parsing only. |
| Internal-coordinate and SONIC construction | `matrix-smith` | `matrix_smith` public API | Consumes ORACLE primitives; never redoes molecular perception. |
| Field fitting and parameter authoring | `matrix-architect` | `matrix_architect` public API | Authors validated fields; does not evaluate production dynamics. |
| Resident field evaluation | `matrix-zaff` | `matrix_zaff` evaluator API | Evaluates ARCHITECT artifacts; does not refit them. |
| Geometry optimization and PES realization | `matrix-link` | `matrix_link` optimizer API | Consumes canonical coordinates and evaluators. |
| Sampling/search strategy | `matrix-sentinel` | `matrix_sentinel` request/response API | Does not own potential evaluation or MD integration. |
| Molecular dynamics and Monte Carlo propagation | `matrix-mifune` | `matrix_mifune` public API | Consumes evaluator and sampling contracts. |
| Solvent/environment construction | `matrix-seraph` | `matrix_seraph` public API | Does not duplicate force-field or dynamics kernels. |
| Reaction-path ensembles | `matrix-rama` | `matrix_rama` public API | Uses shared optimizer/QM contracts. |
| Ensemble clustering and reduction | `matrix-cypher` | `matrix_cypher` public API | Does not generate trajectories. |
| Inspection and exploratory reports | `matrix-niobe` | `matrix_niobe` public API | Read-only consumer of canonical artifacts. |
| Harmonic analysis | `matrix-gf` | `matrix_gf` public API | Owns harmonic observables, not anharmonic fields. |
| Anharmonic field preparation | `matrix-trinity` | `matrix_trinity` public API | Produces normalized fields for solvers. |
| Large-amplitude solution | `matrix-dvr` | `matrix_dvr` public API | Consumes canonical potential/kinetic contracts. |
| VPT2/VCI solution | `matrix-vpt2-vci` | `matrix_vpt2_vci` public API | Does not parse provider output independently. |
| Rovibrational analysis | `matrix-rovib` | `matrix_rovib` public API | Consumes normalized spectroscopy artifacts. |
| Thermochemistry | `matrix-thermo` | `matrix_thermo` public API | Consumes canonical energies and states. |
| Kinetics | `matrix-kinetics` | `matrix_kinetics` public API | Consumes canonical thermochemical/reaction artifacts. |
| Semiexperimental refinement | `matrix-morpheus` | `matrix_morpheus` public API | Consumes canonical computed and observed data. |

## Repository utility boundaries

Repository utilities are clients of package APIs and never scientific owners.

| Utility family | Allowed responsibility | Forbidden responsibility |
|---|---|---|
| Audit and validation | Inspect contracts and report violations | Repair data silently or implement scientific formulas |
| Benchmarks | Measure a canonical API with frozen inputs | Maintain a second production implementation |
| Build and data migration | Produce versioned artifacts through owner APIs | Embed one-off molecule, host or user patches |
| Maintenance | Bootstrap, clean, synchronize and package | Alter scientific results |
| Campaign runners | Compose owner APIs and persist resumable state | Parse/recompute results owned by another package |
| Provider adapters | Translate one external program to/from `matrix-qm` | Define global method-selection policy |

## Portability invariants

1. The same source commit and schemas run on the portable Mac, MAC-STUDIO and
   ORACLE.
2. Host names select configuration records only; they never select scientific
   algorithms.
3. OS/architecture-specific acceleration is behind a protocol with a portable
   reference implementation and numerical-equivalence tests.
4. QM availability is discovered from executable/provider qualification, not
   inferred from a host label.
5. Heavy-job routing is deterministic from requested capabilities, resources,
   backend constraints and configured priority.
6. A remote node is eligible only when reachable, compatible, qualified and
   running the required MATRIX contract version.
7. Missing capability fails closed with an actionable diagnostic; there is no
   silent fallback to a different scientific method.

## Prohibited patterns

- Host-specific scientific branches such as `if hostname == "oracle"`.
- Absolute paths to a developer account or local checkout.
- Duplicate backend registries in Keymaker, CLI and individual workflows.
- Parsing the same QM format outside its provider adapter.
- Direct subprocess/SSH selection inside scientific owner modules.
- Molecule-specific corrections in general runtime code.
- Compatibility aliases that become independent implementations.

## Enforcement

The migration must provide machine-readable ownership and capability
registries, validate uniqueness in tests, scan for prohibited host/path
special cases and run the same contract tests against synthetic profiles for
macOS ARM64, macOS x86_64 and Linux x86_64. Real-machine qualification remains
an explicit deployment gate.
