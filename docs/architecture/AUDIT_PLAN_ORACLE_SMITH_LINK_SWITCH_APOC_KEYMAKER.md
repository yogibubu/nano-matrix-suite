# Audit and integration plan for ORACLE SMITH LINK SWITCH and APOC

## Purpose and decision

This document defines the work required to stabilize the five scientific tools
before their final connection to KEYMAKER. It records the current ownership
boundaries, the frozen backend protocols, the audit gates, and the order of
implementation. The plan is staged: first make the existing contracts explicit
and testable, then remove duplication and overhead, and only after that expose
the complete workflow through KEYMAKER.

The central architectural decision is to keep the electronic-state contract
and matrix transformations in APOC, while keeping the step-dependent reuse
policy in LINK. APOC should not decide when an optimization step is accepted,
which history points are used, or how a trust radius is changed. LINK should
not reimplement CM5, Mayer, orbital-state normalization, or AO-state storage.
If a common low-level representation is needed, it should be a small
backend-neutral contract in `matrix-core`, consumed by both packages, rather
than a dependency from APOC to LINK.

## 1 Current audit

### ORACLE

ORACLE is the authority for molecular perception, connectivity, atom mapping,
symmetry-aware primitive pools, and the immutable handoff consumed by SMITH.
The existing v2 contract is substantially complete. The audit must verify that
all primitive identities, ranks, irreducible-representation blocks, endpoint
connectivity, and provenance hashes are validated before any downstream tool is
called. Endpoint-informed TS combinations must remain separate from ordinary
minimum construction.

Open audit items:

1. Check that incomplete endpoint data fails closed and cannot silently fall
   back to a chemically different topology.
2. Check deterministic ordering and fingerprints for multi-set primitive pools.
3. Add property tests for more than two stationary-point segments, even though
   TS optimization normally uses one well-defined endpoint pair.
4. Measure perception and contract-build time separately from downstream work.

### SMITH

SMITH owns SONIC definition, coordinate-family policies, nonredundant selection,
symmetry ownership, and the reactive-zone extension. Conserved coordinates
retain the ordinary family rules. Only the reactive coordinate class may mix
families when connectivity changes; when connectivity does not change, no
cross-family mixing is allowed. The endpoint-informed path uses the union of
primitive bases from the two connected minima; the missing-endpoint path builds
the reactive pool from all permitted connectivity alternatives and selects the
best validated nonredundant set.

Open audit items:

1. Verify that conserved and reactive masks are mutually exclusive and stable
   under atom reordering.
2. Verify complete rank independently in every degenerate irreducible-
   representation block, not only globally.
3. Confirm that Hessian-based reactive selection is deterministic, preserves
   the conserved block, and reports overlap and coupling diagnostics.
4. Remove duplicate legacy selectors after their test coverage is mapped to
   the current policy.

### LINK

LINK owns geometry optimization, trust-region and RFO/GDIIS decisions, trial
evaluation, finite-difference orchestration, symmetry projection of gradients,
and the schedule for reusing electronic states. Its current SCF state layer
already transports density and Fock matrices together, projects between AO
bases, uses common extrapolation weights, and checks positive semidefiniteness.
This is the correct computational home for geometry-history extrapolation, but
the matrix semantics should be shared with APOC rather than maintained twice.

Open audit items:

1. Separate pure matrix operations from optimization policy and identify any
   duplicated transformations in backend adapters.
2. Confirm that a trial point receives exactly one energy/gradient evaluation
   when its result is already available, including finite-difference branches.
3. Profile fixed overhead: process launch, file parsing, basis cross-overlap,
   serialization, and contract validation.
4. Verify that the trust radius is a declared function of the current
   projected gradient and cannot be selected by backend identity.
5. Check that all accepted and rejected trials record state provenance, protocol
   hashes, SCF counts, and wall time.

### SWITCH

SWITCH owns source parsing, graph normalization, deterministic atom and bond
ordering, geometry seeds, and format round trips. It must remain chemically
agnostic about electronic observables and must not duplicate ORACLE's
perception authority. Its output is the stable molecular-graph and geometry
input contract used by ORACLE and KEYMAKER.

Open audit items:

1. Run round-trip tests for SMILES, XYZ/Xyzin, and enriched contracts with
   explicit atom-map preservation.
2. Check aromaticity, stereochemistry, implicit-hydrogen, and symmetry-seed
   behavior against ORACLE on a shared fixture set.
3. Ensure that unsupported input is reported explicitly rather than silently
   approximated.
4. Reduce import-time work and optional-dependency loading in the CLI path.

### APOC

APOC owns backend-neutral electronic states and observables: AO overlap,
orbitals, occupations, density matrices, optional Fock or Hamiltonian matrices,
transition densities, electron count, CM5 or Hirshfeld charges, Mayer bond
orders, and provenance. It should expose validated, reusable operations for
basis projection and state normalization. It should not own optimizer history,
geometry-step acceptance, trust radii, or backend-specific retry policy.

Open audit items:

1. Compare APOC's `ElectronicState` and LINK's `SCFState` field by field and
   define one canonical representation or a lossless adapter.
2. Make density/Fock projection a single tested implementation with explicit
   covariant and contravariant conventions and electron-count preservation.
3. Add invariant tests for symmetry, Hermiticity, positive semidefiniteness,
   AO dimension, and spin-channel consistency.
4. Keep CM5/Mayer analysis independent of the optimizer and verify that no
   population calculation mutates the reusable state.

## 2 Frozen backend protocols

Every backend uses the same LINK optimizer and the same result schema. Backend
identity selects only the evaluator and its declared capabilities; it must not
select a different optimizer algorithm or a special convergence patch.

| Backend | Derivatives | Initial state | State transfer | Energy/result rule |
|---|---|---|---|---|
| Gaussian/GDV | analytic gradient; optional analytic Hessian | Accurate existing geometry when available; otherwise lower-rung optimized geometry plus Hessian | The first production point reads the HF/STO-3G checkpoint generated with the initial Hessian using `Guess=Read`; subsequent points read the accepted Gaussian checkpoint with the same keyword. Gaussian performs basis/orbital transfer internally. Explicit LINK projection/extrapolation remains an alternative mode for ablation, portability, or cases where it is demonstrably advantageous | Final converged SCF energy in Hartree; exact precision preserved |
| ORCA | analytic or declared numerical derivative | Same initialization ladder | Backend cross-overlap/native projection when available; otherwise validated shared projection | Final single-point energy in Hartree |
| eT | analytic or energy-only route | Same initialization ladder | Only declared state representations; otherwise standard guess with audit event | Requested total state energy in Hartree |
| PySCF | analytic or energy-only route | Same initialization ladder | In-process AO cross-overlap and joint density/Fock transfer | Exact in-process result, no text round trip |
| PyFock | analytic or numerical route | Lower-rung seed as declared by manifest | In-process array-level joint transfer and extrapolation | Exact array result with explicit SCF accounting |

The immutable common rules are:

1. State following uses APOC; minimum overlap is 0.70 and ambiguity margin is
   0.05.
2. Gradients are symmetrized after backend or finite-difference evaluation and
   before SONIC covector projection.
3. Energy-only routes use LINK finite differences in the declared
   totally-symmetric SONIC coordinates.
4. Independent displaced points are parallelized, with backend thread counts
   fixed in the manifest.
5. First-point initialization and subsequent reuse events are counted
   separately in telemetry.
6. Density and Fock/Hamiltonian transfer is joint whenever LINK performs an
   explicit transfer: one geometry predictor and one set of weights are used
   for both. Every projected or extrapolated state is checked for finite
   values, Hermiticity, positive semidefiniteness where applicable, AO
   compatibility, spin consistency, and electron count. Gaussian same-basis
   restarts use the native checkpoint path (`Guess=Read`) from the first
   HF/STO-3G Hessian checkpoint onward, including a change of basis when
   Gaussian accepts the checkpoint, and are not unpacked, text-formatted,
   projected, or extrapolated by LINK in the default mode.
   LINK's explicit projection/extrapolation path remains available as a
   separately selected alternative and must be benchmarked against the native
   route.
7. No backend-specific optimizer patch is permitted. A backend lacking a
   verified state representation falls back to the standard guess and records
   the reason.
8. The canonical initialization protocol remains: use the supplied accurate
   geometry if it is already available; otherwise optimize and compute the
   lower-rung Hessian, then start the higher-rung calculation from that geometry
   and Hessian. If a higher-rung Hessian is evaluated at an existing geometry,
   transform it to SONIC with B-prime without an unnecessary geometry change.

The manifest must remain the single source of truth for method, basis,
convergence, grid, memory, thread count, machine, and state-transfer options.

## 3 Cleanup and optimization plan

### Phase A Freeze and inventory

1. Create a clean integration branch from the current stable commit.
2. Record all local modifications, untracked artifacts, generated files, and
   obsolete version directories; do not delete anything until ownership is
   confirmed.
3. Build a symbol-level inventory of public APIs, schemas, manifests, CLIs,
   and tests for the five tools.
4. Mark each duplicate implementation as `keep`, `adapt`, or `remove`.
5. Freeze the protocol manifests and calculate their hashes for the audit
   report.

**Gate A:** clean import of all five packages, schema validation, and a passing
contract smoke suite.

### Phase B Canonical electronic-state layer

1. Choose APOC's state fields as the semantic authority.
2. Implement a lossless LINK adapter or move only backend-neutral matrix
   primitives to `matrix-core`; do not move optimizer policy into APOC. For
   Gaussian, make native checkpoint restart the first-choice path and retain
   explicit matrix transport as a separately selected alternative for
   ablations, portability, or a measured benefit; it is not the Gaussian
   default.
3. Consolidate projection, extrapolation, Hermiticity, PSD, electron-count,
   and basis-compatibility checks into one implementation.
4. Add round-trip tests for Gaussian, ORCA, eT, PySCF, and PyFock fixtures,
   plus Gaussian `Guess=Read` regression tests for both same-basis and
   cross-basis restarts, proving that no unnecessary LINK matrix round trip
   occurs in the default mode. Keep a second regression path for explicitly
   requested external projection/extrapolation.
5. Add paired benchmarks for native Gaussian restart versus explicit LINK
   projection/extrapolation, reporting preparation time separately from QM
   time and retaining the external path as an auditable alternative.

**Gate B:** bitwise or tolerance-defined equivalence of matrices and energies
for all adapters, with no increase in SCF failures or optimizer evaluations.

### Phase C Tool cleanup and performance

1. ORACLE: remove duplicate primitive serialization and cache immutable
   fingerprints.
2. SMITH: unify ordinary and reactive selectors behind the frozen policy;
   retain explicit no-mixing behavior for nonreactive systems.
3. LINK: cache parsed manifests, basis maps, and reusable projectors; avoid
   duplicate energy or gradient reads; keep telemetry lightweight and
   structured.
4. SWITCH: defer optional imports and reduce repeated graph and geometry
   conversion.
5. APOC: cache AO ownership and cross-overlap objects only within a validated
   state signature; never reuse across incompatible basis or atom order.
6. Run profiling before and after each change on small, medium, and large
   systems.

**Gate C:** lower fixed overhead, unchanged scientific results, and no new
backend-specific branches in optimizer decisions.

### Phase D KEYMAKER integration

1. Expose one versioned readiness contract per tool.
2. Make KEYMAKER resolve the workflow and manifests, while scientific packages
   execute only their owned operations.
3. Route SWITCH -> ORACLE -> SMITH -> LINK/APOC through immutable artifacts and
   provenance hashes.
4. Keep ARCHITECT, TRINITY, and later tools outside this integration until the
   five-tool path passes the complete acceptance suite.
5. Add dry-run, failure, resume, and provenance-replay tests in KEYMAKER.

**Gate D:** a complete minimum, noncovalent complex, TS endpoint pair, and
energy-only backend workflow can be launched, resumed, and audited from
KEYMAKER without package-internal imports that bypass the contracts.

## 4 Acceptance matrix

The final acceptance suite must include:

- covalent and noncovalent minima with symmetry preservation;
- a TS with two available endpoints and reactive inter-family mixing;
- a TS without endpoints using the reactive primitive pool;
- an unchanged-topology case proving that cross-family mixing is disabled;
- Gaussian/GDV, ORCA, eT, PySCF, and PyFock routes;
- analytic-gradient, numerical-gradient, and energy-only routes;
- first-point versus subsequent-point SCF counts and total wall time;
- projection/extrapolation enabled versus disabled at equal resources;
- malformed, incomplete, incompatible, and ambiguous contracts;
- restart and provenance replay through KEYMAKER.

Scientific equivalence is assessed from energies, gradients, Hessian
classification, symmetry, SONIC rank, electronic-state invariants, and final
geometry. Performance is reported separately as QM time, orchestration time,
SCF cycles, and total wall time.

## 5 Deliverables for the next session

1. A clean inventory report and duplicate-code map.
2. A proposed canonical electronic-state interface and dependency diagram.
3. Frozen backend manifests with a machine-independent validation report.
4. Baseline benchmark tables for the five transfer modes and five backends.
5. A small first implementation batch limited to Phase B, followed by tests and
   review before any KEYMAKER wiring.

No ARCHITECT, TRINITY, or other downstream integration should begin until Gates
A-D are passed and the protocol hashes, scientific outputs, and performance
baselines are archived.
