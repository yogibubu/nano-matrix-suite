# KEYMAKER: evidence, artifacts, restart and empirical costs

## Implemented scope

This development implements the four additions to scientific planning:

1. Evaluate tool-owned gate evidence against a frozen plan.
2. Register scientific artifacts with explicit identity and byte integrity.
3. Checkpoint campaign runs, decide reuse, and recover existing remote jobs.
4. Calibrate subsequent cost estimates from qualified completed runs.

The existing protocol library and provenance ledger remain authoritative.
Scientific owners retain responsibility for physical decisions and tolerances.
No electronic-field acquisition, joint observable fit or coupled-state model
is added by this work. No calculation, deployment or remote synchronization is
performed by the lifecycle CLI.

## Common command interface

From the checkout:

```sh
scripts/reference-python -m matrix_core.scientific_lifecycle ACTION \
  --workspace /absolute/project --request arguments.json
```

The registered console entry point is `matrix-keymaker-science` after package
installation. `arguments.json` contains keyword arguments for the action's
public Python function. Plans, identities and runtime snapshots are embedded
JSON objects, not paths automatically interpreted as nested requests.
Output is JSON on stdout. Invalid requests exit 2. Successful inspection does
not mean a scientific gate passed: inspect the returned status.

| CLI action | Python API |
| --- | --- |
| `register-artifact` | `ScientificArtifactRegistry.register` |
| `register-evidence` | `register_owner_evidence` |
| `review` | `evaluate_scientific_plan` |
| `records`, `runs` | Registry/campaign replay |
| `runtime` | `capture_runtime_snapshot` |
| `prepare`, `start`, `interrupt`, `fail`, `complete` | Campaign transitions |
| `reuse` | `ScientificCampaign.reuse_decision` |
| `calibrate` | `calibrate_cost` |
| `calibrate-plan` | `build_calibrated_plan` |
| `remote-runtime` | `probe_remote_runtime` |
| `remote-handle` | `capture_remote_resume_handle` |
| `recover` | `recover_remote_job` |

Runtime and remote actions do not require `--workspace`. Remote actions require
matrix-gui and use its existing SSH transport. `records` and `runs` need no
request file. Other actions require their API arguments. Strict JSON input
rejects duplicate keys, nonfinite numbers and files exceeding 16 MiB.

## Scientific artifact registry

`matrix_core.scientific_artifacts.ScientificArtifactRegistry(workspace)` uses
the existing locked, hash-chained `ProvenanceLedger`. Artifact bytes are copied
to `state/scientific-artifacts/<sha256>` through a private snapshot and atomic
publication. The source can subsequently move without invalidating the stored
copy. Every lookup verifies provenance and the stored content digest.

Registration requires:

- `source`, `artifact_schema`, approved `protocol_id`, `run_id`, `role`;
- `identity`, containing all fields shown below;
- optional JSON `metadata`.

```python
identity = {
    "molecule_id": "molecule-42",
    "isotopologue_id": "isotopologue-42",
    "electronic_state": "S0",
    "method": "explicit-method",
    "basis": "explicit-basis-or-none",
    "coordinate_frame": "continuous-frame-with-defined-origin",
    "geometry_sha256": reference_geometry_sha256,
    "atom_order_sha256": atom_order_sha256,
    "units": {"energy": "hartree", "coordinates": "angstrom"},
}
```

The two hashes are producer-computed canonical identities of the reference
geometry and atom ordering; they must be lowercase SHA-256 strings. The
registry does not guess canonicalization or molecular identity from filenames.
State, isotope, method, basis, frame and units are compared exactly against
consumer-supplied expectations. There is no implicit conversion. Metadata and
producer identity are declarations, not authentication or physical certificates.

`registry.get(id, expected_identity=..., artifact_schema=...)` verifies a binding;
`registry.path(...)` resolves its checked immutable copy;
`registry.planning_input(...)` produces the existing planner input declaration.
Outputs used as evidence must have role `output` and a schema actually declared
by their producer protocol. An arbitrary JSON file is not promoted to a valid
scientific output by being registered.

## Plan → outputs → evidence → review

`matrix_core.scientific_evidence.register_owner_evidence` accepts an existing
`ScientificValidationRecord`, with:

- the frozen `plan` and exact `criterion_id`;
- `validation.subject` equal to that criterion ID;
- the correct scientific owner (LINK, TRINITY/SATI, ROVIB/LOCK, or another
  registered operation owner);
- `metric_units` for every metric, registered `source_artifact_ids`, scientific
  `identity` and exact `run_id`.

The source artifacts must belong to that same protocol and run. The adapter
stores the original owner decision, metrics, thresholds and context, and binds
them to plan/protocol digests. It does not produce a new physical decision.
CLI `register-evidence` accepts `validation` in the existing serialized
`matrix.core.scientific_validation.v1` form.

`evaluate_scientific_plan(plan, registry, evidence_ids=...,
expected_identities=...)` requires consumer identity for every protocol in the
plan. It reconstructs the plan from its request and the current frozen library,
then verifies every evidence/source artifact before evaluating exact requested
metric units and comparison operators.

Results distinguish `passed`, `failed` and `unverified` per gate. Missing owner
evidence or missing target metrics stay unverified. Owner failure, a violated
numerical target, incompatible units or conflicting run evidence cannot pass.
Malformed or mismatched scientific identities reject the review. Global
physical accuracy and execution authorization remain false even when all
recorded gates pass: the result is an evidence review with explicit scope.

## Campaign checkpoints and reuse

`matrix_core.scientific_campaign.ScientificCampaign(registry)` persists its
state in the same ledger. State transitions use a separate campaign lock, so
concurrent transitions cannot both advance the same prior state.

1. `prepare` takes the plan, exact `protocol_id`, explicit `parameters`,
   `input_bindings` (input name → registry ID), `input_identities`,
   `output_identity` and a captured `runtime`.
2. The existing authorized executor starts its work. `start(run_id, ...)`
   records that boundary; it never launches the calculation.
3. `interrupt`/`fail` retain prior identities, handles and diagnostic reasons.
4. Register actual outputs and tool evidence using the returned run ID.
5. `complete` requires all declared required outputs, passing owner gates for
   this exact run, `expected_identities`, and actual `measurements`. Evidence
   must refer exclusively to the bound completed outputs.

Runtime capture hashes explicit code/backend files and the actual interpreter,
records installed distribution versions, host, architecture, ABI and supplied
configuration. The caller must include all scientifically relevant code,
native libraries, backend configuration, thread/worker limits and parameters.
No completeness claim is made from a version string alone. Capture it on the
node performing the calculation, and recapture before requesting reuse.

`reuse_decision(run_id, **same_preparation_arguments)` returns one of:

- `reuse_verified_outputs`: unchanged scientific requirements, inputs, runtime,
  parameters, outputs and currently passing evidence;
- `reattach_existing_job`: active/interrupted/unknown run with a pinned remote
  handle; no automatic resubmission;
- `inspect_checkpoint`: unresolved local state without a remote handle;
- `await_execution_authorization`: prepared work;
- `new_attempt_requires_authorization`: incompatible or invalidated work.

Changes only to objective wording or cost estimates need not repeat valid
calculations. The decision records both the evidence's original plan digest
and the requesting plan digest; protocol chain, gate targets, inputs, parameters
and runtime must still match. Failed attempts remain in history. Retrying means
preparing a new attempt, not rewriting an old success/failure.

## Remote recovery

New submissions through `run_remote_keymaker_job` record original and staged
request hashes plus their command. A changed source request during staging is
rejected before launch. `capture_remote_resume_handle` checks submission
metadata, local request bytes, remote request bytes and a fresh remote runtime
snapshot. A campaign remote start additionally requires matching
`parameters.execution_request_sha256` and `parameters.execution_command`.

`recover_remote_job` checks these identities again, inspects the existing PID
and exit marker once, and optionally collects a finished job into a **new**
destination. It returns running, finished, failed or unknown; SSH errors
propagate. It never restarts, cancels or resubmits work. Collected raw results
are retained alongside localized result paths and still need artifact and
owner-evidence validation. Recovery does not itself complete a campaign run.

The remote interpreter must already have these modules installed. Use an
absolute interpreter path and canonical remote job paths without spaces.
Legacy metadata without pinned request hashes needs explicit reconciliation;
it is not silently adopted. A vanished PID without an exit marker remains
unknown. The existing PID-based transport cannot prove process identity after
PID reuse, so a live PID alone never qualifies a reusable scientific result.

## Measurements and automatic cost calibration

Completed runs require `elapsed_seconds`, nullable `cpu_seconds`, nullable
`peak_memory_bytes`, positive integer `work_units`, `unit`, nonempty `workload`
descriptor and explicit `measurement_scope`. Use measured values from the
owner/backend; unknown CPU or memory stays null.

`ExecutionTimer` can wrap an already authorized operation. It measures enclosed
wall time and the calling Python process's CPU only. It does not claim to
measure child/remote CPU or peak memory. Supply separately measured peak bytes
only if available; do not include waiting/polling time as solver time without
declaring that measurement scope.

`calibrate_cost(campaign, protocol_id=..., runtime=..., workload=...,
work_units=..., unit=..., measurement_scope=..., minimum_samples=3)` selects
only completed runs with current valid outputs/evidence and identical protocol
digest, runtime, workload, work unit and measurement scope. Mismatches are
reported as excluded samples. Fewer than the minimum samples leaves the cost
unknown. Calibrations report source run IDs/digests, median time per unit,
scaled observed minimum/maximum durations, and observed maximum peak memory
with its sample coverage. The observed range is not a confidence interval or
future runtime bound; memory is not extrapolated.

`build_calibrated_plan(request, campaign, workloads=...)` fills missing planner
estimates from those calibrations and returns `{plan, calibrations}` with a
bundle digest. `workloads` maps exact planned protocol IDs to the arguments
above, excluding `protocol_id` and `minimum_samples`. Explicit caller estimates
are preserved. Unqualified/missing samples leave partial costs and unknown
budget feasibility in the existing planner.

## Implementation checks

Functional qualification: 246 tests passed, including 60 new lifecycle cases;
the same 60 new cases pass against clean Git sources with only this feature
overlaid. An isolated wheel installation completes the actual console-command
cycle. Concurrent transitions/registrations and simulated SSH/SCP recovery are
covered. Scientific decisions and calibration timings in these fixtures are
synthetic; live remote deployment and molecular accuracy are not certified.
See `docs/reports/keymaker_scientific_lifecycle_20261023/README.md` for evidence.
