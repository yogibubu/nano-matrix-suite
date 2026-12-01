# ADR-0013 — Keymaker workflow orchestration contract

## Status

Accepted for workflow schema `matrix.workflow.v1`.

## Decision

Keymaker is the user-facing guide and workflow orchestrator for MATRIX. It does
not implement molecular perception, coordinate construction, geometry
realization, force-field construction, vibrational analysis or structural
refinement. Those capabilities remain owned respectively by ORACLE, SMITH,
LINK, ARCHITECT, TRINITY and MORPHEUS.

The GUI consumes the public, GUI-independent API in `matrix_core.workflow`:

- `recommend_workflow_recipe` proposes a deterministic recipe from the stated
  objective;
- `build_workflow_plan` creates the auditable plan;
- `workflow_step_readiness` explains missing dependencies, sections, artifacts
  and confirmations;
- `confirm_workflow_step`, `start_workflow_step`,
  `complete_workflow_step`, `fail_workflow_step` and
  `restart_workflow_step` implement the lifecycle;
- `write_workflow_plan` persists state atomically under
  `state/matrix-workflow.json`.

Natural-language interpretation is a separate, earlier boundary implemented
in `matrix_core.intent`.  `DeterministicIntentCompiler` converts the four
explicit interview fields into `matrix.keymaker.intent.v1`; ambiguous,
unsupported or incomplete requests select no workflow.  Intent compilation
always serializes `execution_authorized=false`.  A
`DeterministicPlanAssembler` may build a plan only from a resolved intent, and
the compilation is persisted under `state/keymaker-intent.json` before the
workflow exists.  Consequently, neither a future language model nor its prose
response can authorize a local, remote or costly action.

ADR-0018 extends this boundary to complete free-form English and Italian
requests. `GuardedLanguageIntentCompiler` may accept a proposal from an AI
provider, but discards executable or authorization fields and sends only the
four allowed text fields through the deterministic compiler. Provider failure
falls back locally. Typed QM requirements and structured incompatibilities are
stored in the same intent record; they do not authorize capability selection.

Result narration has the reciprocal boundary.  A narrator receives only a
compact `ResultContext` containing workflow status, step identifiers, artifact
identifiers and recorded failures.  Coordinates, Hessians, logs and other
large numerical payloads remain versioned artifacts interpreted by their
scientific owners.  This prevents conversational context from becoming an
untracked numerical data path.

Scientific outputs are never inferred merely from a process exit status. A
completed step records the sections and versioned artifacts that downstream
steps may consume. Remote or potentially expensive work must cross an explicit
confirmation gate. Execution and job monitoring remain separate from the plan
model, so the same contract can drive the desktop GUI, a CLI or a future remote
service.

## First executable recipe

`structure_to_sonic` is the first recipe connected end-to-end. The coordinator
in `matrix_gui.structure_to_sonic` only submits existing ORACLE and SMITH
actions; it owns no perception or coordinate algorithm. Its gates require:

1. ORACLE output sections `BASIC`, `SYMMETRY`, `TOPOLOGY`, `SYNTHONS` and
   `PRIMITIVES`, together with JSON, human-readable and topology reports;
2. a successful topology/PIC inspection;
3. SMITH `GIC` and `SYCART` sections, full target rank and one diagnostic entry
   for every SONIC coordinate;
4. an explicit opening of the shared motion viewer before the visualization
   step is recorded as complete.

The GUI polls the asynchronous jobs and exposes their progress without
blocking the interface. The terminal entry point executes the same coordinator
and therefore applies the same gates. Both persist the recipe-specific state
under `state/structure-to-sonic.json`, while the generic plan remains the sole
source of workflow readiness under `state/matrix-workflow.json`.

## Geometry optimization recipe

`geometry_optimization` is the second end-to-end coordinator. It reuses the
same verified ORACLE and SMITH contracts, then stops at the plan's costly-work
confirmation gate. The user must select an E/G/H provider and authorize LINK;
process completion alone is insufficient. The coordinator requires the LINK
optimizer summary schema, `converged=true`, the optimized enriched XYZ and a
successful final ORACLE reanalysis before producing
`matrix.workflow.final_structure.v1`.

Local and remote execution share the same `link_optimize_action`. In remote
mode the whole LINK process runs under `nohup` in the remote MATRIX checkout,
not inside the GUI process. The monitor records host, remote job directory,
exit status and fetched artifacts in `remote-link.json`. Loss of the local
monitor never implies cancellation of the remote job. SSH is attempted only
after the explicit confirmation gate; capability profiles may additionally
mark a machine as requiring VPN.

Suite-wide Keymaker scheduling is governed by the later
`matrix.host-capability-snapshot.v1` contract. A generic remote target must be
fresh, commit/ABI-compatible and capable of the requested package before the
request is staged and executed through the persistent SSH monitor described in
`MATRIX_MULTI_HOST_EXECUTION.md`. The specialized LINK monitor remains the
authoritative transport for the geometry-optimization recipe.

## MSR semiexperimental-refinement recipe

When the user states that the starting point is an MSR file, Keymaker selects
`msr_semiexperimental_refinement`. This is an executable contract rather than
advice to run MORPHEUS manually. Keymaker must:

1. locate or request the MSR file and preserve a copy under the project
   `inputs/` directory;
2. validate the legacy geometry, isotope blocks, rotational observations and
   route controls through the MORPHEUS importer;
3. submit the minimal `matrix semiexp --job ... --xyzin ... --outdir ...`
   action, leaving robust-loss selection, SONIC construction, LINK hybrid
   back-transformation and structural gating to MORPHEUS's automatic contract;
4. retain the free fit as the experimental reference and, when explicitly
   requested, perform a second fit with documented Gaussian priors on selected
   soft SONIC coordinates; both fits use exactly the same retained observations;
5. exclude rotational constants only through explicit `LABEL:COMPONENT`
   records. Keymaker never invents an outlier threshold or silently removes a
   measurement; the comparison contract records every exclusion;
6. accept the constrained workflow only when `reliable=true`, the fit is full rank and
   well conditioned, and the structural-displacement gate passes;
7. verify that the final delivery directory contains exactly the preserved MSR
   input, any external starting geometry, refined XYZ, reliability JSON, run
   manifest, free/constrained comparison JSON, HTML report, standalone LaTeX and the valid PDF produced by
   compiling that LaTeX source.  The
   coauthor report includes the Cartesian geometry first, the final SONIC
   geometry with posterior uncertainties, and an embedded molecular figure.

Keymaker records `matrix.morpheus.observations.v1`,
`matrix.morpheus.refined_structure.v1`, `matrix.morpheus.reliability.v1` and
`matrix.morpheus.fit_comparison.v1`, `matrix.morpheus.coauthor_latex.v1` and
`matrix.morpheus.coauthor_pdf.v1` in the
persistent workflow plan. A zero
process exit status without these verified artifacts never completes the plan.

## Hybrid DVR/GVPT2 spectroscopy recipe

`hybrid_anharmonic_spectroscopy` is a dependency graph, not a molecule-specific
script.  It serializes stationary Hessian acquisition, relaxed SONIC path
construction, path-block selection, transverse anharmonic acquisition and
variational solution before the two branches may be assembled.  The costly QM
steps retain separate confirmation gates.

`matrix_gui.hybrid_anharmonic` is the persistent Keymaker controller for the
implemented artifact-resume boundary.  It accepts a stationary harmonic FCHK
and one or more pairs of flanking path geometries, submits the general TRINITY
backend, and persists inputs, numerical gates, job state and outputs under
`state/hybrid-anharmonic.json`.  A completed selective-anharmonic log and a
DVR/VCI level table produce the final spectrum; otherwise the same run stops at
a validated partition and can write the provider input.  Restart never changes
the accepted mode block or thresholds silently.

The graphical and terminal front ends use this same controller.  The
controller contains no alignment, normal-mode selection, Gaussian parsing or
spectral arithmetic: these remain respectively in the provider-independent
TRINITY layer and the Gaussian adapter.  Completion requires the
`matrix.trinity.hybrid-vibrations.v1` report with `status=complete`, not merely
a zero process return code.

## Initial recipes

The v1 registry covers structure-to-SONIC, geometry optimization, PES
scan/exploration through LINK–SENTINEL, vibrational analysis, ARCHITECT/ZAFF
construction, MORPHEUS semiexperimental refinement and ORACLE structural
improvement, together with hybrid DVR/GVPT2 spectroscopy.

SENTINEL is represented as LINK's external next-point backend rather than as a
scientific MATRIX tool. ARCHITECT is the only ZAFF constructor. These ownership
rules are regression-tested.

## Compatibility

The serialized format is described by the packaged JSON Schema
`schemas/workflow-v1.schema.json`. Incompatible changes require a new schema
identifier; adding recipes or optional behavior does not.

## Language-contract validation

`tests/fixtures/keymaker/language_v1.json` freezes equivalent English and Italian
requests for every current recipe plus ambiguous, unsupported and
underspecified cases.  The benchmark scores exact intent status, exact recipe
selection and the invariant that execution remains unauthorized.  It can be
run with `python tools/benchmarks/run_keymaker_intent_benchmark.py`; any future AI-backed
intent compiler must satisfy this contract before it can be exposed by the GUI
or CLI.
