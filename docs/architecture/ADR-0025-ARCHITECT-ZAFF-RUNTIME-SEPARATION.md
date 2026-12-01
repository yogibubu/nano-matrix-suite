# ADR-0025: Separate ARCHITECT construction from the ZAFF runtime

## Status

Accepted and implemented.

## Context

`matrix-architect` historically owned both construction of ZAFF force fields
and their analytic E/G/H execution.  LINK consequently exposed `architect` as
a potential backend and imported the construction package during ordinary
force-field use.  Runtime resolution could also compile a transferable field
before falling back to GFN-FF.  These choices mixed an expensive
model-authoring workflow with a reusable potential backend and introduced
reversed dependencies on LINK and MIFUNE.

MATRIX requires three genuinely distinct execution paths:

1. energy only;
2. energy and analytic Cartesian gradient;
3. energy, analytic Cartesian gradient and analytic Cartesian Hessian.

Large-system sessions must be able to retain pair lists, FMM plans and other
prepared state between evaluations.

## Decision

The dependency-light common contract lives in `matrix_engines.potential`.
Resident and external potentials implement the same `PotentialBackend` and
`PotentialSession` protocols.  Capability records declare derivative order,
batch support, resident execution, persistent pair lists and FMM,
polarization, reaction fields, devices and thread safety.

A new `matrix-zaff` package will own the resident ZAFF runtime.  It will load
an immutable, versioned field artifact and expose the three derivative paths.
It will not depend on ARCHITECT, LINK, SENTINEL, MIFUNE, ORACLE, APOC or
electronic-structure adapters. It may depend on SMITH as the executable
coordinate engine for compiled SONIC charts; SMITH never depends on ZAFF.

ARCHITECT remains the explicit model constructor.  It may consume ORACLE,
APOC, SMITH, QM backends and fitting services, and it writes validated ZAFF
artifacts and library entries.  Runtime library lookup is read-only and never
compiles a field implicitly.  Missing coverage selects the declared GFN-FF
backend through the common resolver.

The sole backend name is `zaff`.  The legacy `architect` backend alias is
removed from the CLI, GUI and orchestration layers.  `ARCHITECT` denotes only
the explicit construction and parameterization workflow.

## Migration invariants

- Existing ZAFF JSON artifacts remain readable during the first migration.
- Numerical energy, gradient and Hessian results must remain bitwise identical
  where the existing NumPy path is deterministic.
- No consumer imports `matrix_architect` after its migration.
- A prepared ZAFF session loads and validates its field once.
- Energy-only execution must not run gradient or Hessian kernels.
- Gradient execution must not run Hessian kernels.
- No numerical derivative fallback is introduced by the common contract.
- Every migration step leaves the complete test suite passing.

## Planned ownership

ARCHITECT retains acquisition, fitting, parameter transfer, prior generation,
calibration, validation and library authoring.

The ZAFF runtime receives the compiled-model schema and loader, analytic
bonded and non-bonded kernels, executable coordinate program, persistent
neighbor/FMM operators, charge response, polarization, confinement and CPCM.
It also owns resident water-model parameters and potential evaluators; initial
solvent-shell construction remains a model-construction/sampling concern.

The runtime migration has moved the radial, bonded, non-bonded/FMM,
charge-response, induced-dipole, confinement, CPCM and variational-cavity
kernel families. ARCHITECT temporarily re-exports selected Python APIs so
existing construction callers remain source compatible. Local charge
electrostatics consumes a structural response
protocol rather than importing ORACLE: perception owns the response object,
whereas ZAFF owns its analytic E/G/H contraction.  The rigid-water adapter
lives in MIFUNE and consumes ZAFF kernels. SONIC value, B-matrix and analytic
second-derivative execution now reside in ZAFF, using the frozen coordinate
definitions supplied by SMITH without importing ARCHITECT.

LINK's off-stationary curvilinear Hessian transformation also consumes the
resident ZAFF B-prime API directly. Generic constrained linear and
multi-component property-surface fitting lives in `matrix-qm`, where TRINITY
can use it without depending on the force-field constructor; ARCHITECT retains
source-compatible Python facades for existing construction workflows and
serialized schemas. Static architecture tests reject both imports of and
package requirements on `matrix-architect` from runtime consumers.

ARCHITECT's own construction implementation imports canonical ZAFF and QM
modules directly. Its compatibility modules are restricted to the public
package boundary and are not valid internal dependency edges. This keeps old
Python construction clients readable while ensuring that new ARCHITECT code
cannot accidentally treat a compatibility facade as the runtime owner.

The transferable diagonal seed evaluator has also moved into `matrix-zaff`.
Its Cartesian R/A/D Hessian contraction uses a small independent second-order
AD kernel and does not import the SMITH special-coordinate convention.
ARCHITECT retains seed compilation, GAFF/MM3 transfer and prior generation.
Those authoring functions now live in `matrix_architect.seed_compiler`.
`matrix_architect.seed_runtime` contains no evaluator implementation: it is a
source-compatibility facade whose resident classes and functions are identical
to the objects in `matrix_zaff.seed_runtime`.
The common backend now enables seed artifacts through three independent
entry points. The general energy-only path bypasses Cartesian B matrices,
electrostatic fields, charge-response geometry derivatives and cavity
derivatives; E+G retains persistent pair-list/FMM state, while E+G+H invokes
the complete analytic stationary-point kernel. The fast rigid-torsional batch
remains the still leaner exploration zoom.

Read-only manifest resolution follows the same rule. ARCHITECT reuses
`matrix_zaff.library` for schema v2, fingerprints, monomer lookup, explicit
resolution and exact/fallback selection. Only creation, publication, promotion
and the explicitly requested transferable compilation cache remain in the
authoring package. Resolution provenance uses the backend names `zaff` and
`gfn-ff`; the historical composite strings are not runtime identifiers.

## Consequences

ZAFF becomes equivalent at the orchestration boundary to GFN-FF and other
potential backends, while retaining the efficiency of an in-process resident
engine.  ARCHITECT can evolve its fitting procedures without forcing changes
or heavy dependencies into production optimization, sampling, dynamics or
spectroscopy workflows.
