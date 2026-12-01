# Scientific planning in KEYMAKER

## Purpose and boundary

`matrix_core.scientific_planning.build_scientific_plan(request)` turns an
objective into a reviewable proposal using the installed, digest-verified
KEYMAKER protocol library. It covers every registered approved protocol,
including protocols registered after this planner was written. It does not
maintain a second list of scientific procedures or change frozen protocols.

The output identifies protocol candidates, dependency order, scientific owners,
exact routes/options, required inputs, expected outputs, acceptance gates and
cost estimates. Every proposal records the library and protocol SHA-256 values
and a digest of the complete plan, including the original request.

Planning does not import scientific owners, inspect artifact payloads, invoke
backends, submit jobs or grant execution authorization. The returned flags are
`execution_authorized=false` and `physical_accuracy_certified=false`.

## Use

Save a request such as:

```json
{
  "schema": "matrix.keymaker.scientific_plan_request.v1",
  "objective": "Calcolare lo spettro rovibrazionale con LOCK",
  "protocol_id": "lock-rovibrational-workflow.v1",
  "available_artifacts": []
}
```

Run from the reference checkout:

```sh
scripts/reference-python -m matrix_core.scientific_planning request.json > plan.json
```

`matrix-keymaker-plan request.json` is also registered as a console entry point
for subsequent package installations. No environment reinstallation is needed
to use the module invocation above. Both interfaces print JSON; they do not
execute a plan. Malformed requests exit with status 2; a successfully generated
proposal, including an unresolved one, exits with status 0. Inspect the plan's
`status` to determine which information is still required.

Python callers use:

```python
from matrix_core.scientific_planning import build_scientific_plan

plan = build_scientific_plan(request)
```

The request schema is packaged at
`matrix_core/schemas/scientific-plan-request-v1.schema.json`. The API also
enforces protocol membership, exact gate identity, unique artifact declarations
and finite costs. CLI JSON rejects duplicate keys and nonfinite constants and
has a 1 MiB input limit. No arbitrary Python code is deserialized or evaluated.

## Objective and protocol choice

With `protocol_id`, KEYMAKER resolves the exact registered identifier or alias
and requires approved status for the selected protocol and all dependencies.
Explicit selection still requires scientific review of whether the protocol
addresses the objective.

Without `protocol_id`, the planner ranks approved protocol IDs, titles,
calculation classes and aliases using normalized word overlap. A documented
Italian-to-English vocabulary covers common spectroscopy and derivative terms.
Candidate scores are word counts, not probabilities or claims of semantic
understanding. Automatic proposals require at least two matched words and a
margin of two over the next candidate. Ambiguity yields `needs_clarification`,
candidate IDs and matched terms. Broader objectives may require a human to
choose or compose an additional workflow; keyword retrieval does not establish
scientific equivalence.

## Missing data and provenance

Each required input is taken from its protocol manifest, with its exact name
and schema. Declare available data with:

```json
{
  "name": "surface",
  "schema": "matrix.lock.lam_rotation_surface.v1",
  "reference": "/absolute/path/lock-surface.npz",
  "protocol_id": "lock-rovibrational-workflow.v1"
}
```

Put this object in `available_artifacts`. Its status becomes
`declared_unvalidated`: existence, digest, molecular identity, state, units,
coordinate frame and scientific validity remain the consumer's responsibility.
Unscoped declarations can match the same name/schema at multiple steps; use
`protocol_id` to bind inputs explicitly when their meanings differ. Duplicate
or ambiguous declarations are rejected.

Missing required inputs appear in `missing_data`. Prior steps' outputs with
matching schemas are listed as `upstream_candidates`, with status
`planned_not_produced`. The planner never treats a matching schema alone as
proof that an upstream output supplies the required scientific input.

In particular, the new common molecular-surface artifact does not automatically
become a LOCK LAM surface. The adapter and its metric construction must run
before declaring the `matrix.lock.lam_rotation_surface.v1` input above.

## Costs and budgets

Supply `cost_estimates`, keyed by exact protocol ID in the selected dependency
chain. Each entry requires a positive integer `work_units`, an explicit `unit`,
positive `seconds_per_unit`, and a `calibration_reference` identifying the
measurement or justified estimate. Counts and calibrations must apply to the
same workload/backend/hardware. KEYMAKER calculates:

`serial_seconds = work_units * seconds_per_unit`

The plan keeps the supplied calibration and workload alongside each estimate.
It sums serial durations across all dependency steps. A missing calibration
produces an unknown step, a partial subtotal and `total_serial_seconds=null`.
Memory and wall time remain unknown because no scheduling or scaling model is
assumed. Calibrations are declarations and are not independently certified.

Optional `maximum_serial_seconds` is compared with that sum. If even the known
subtotal exceeds it, the plan is `over_budget`. With unknown steps, an otherwise
unexceeded budget has status `unknown`; complete estimates within the limit
give `within_estimate`, not a guarantee. The planner neither changes a protocol
nor launches a cheaper alternative to satisfy the budget.

## Acceptance and statuses

Every manifest gate becomes a criterion with a stable ID, exact requirement,
`evidence_required=true` and `status=not_evaluated`. Optional
`acceptance_targets` can add explicit numerical predicates, each containing:

- `protocol_id` and `gate`: exact registered protocol and gate text;
- `metric`, `unit`, `operator` (`<=`, `>=` or `==`) and finite `threshold`.

These targets express requested measurements; they do not weaken or replace
the owner's gate. No tolerances are invented, no gate is marked passed, and
the planner does not evaluate result artifacts. Qualitative gates still need
owner-specific evidence and review.

Plan statuses are `needs_clarification`, `needs_inputs`, `over_budget`, and
`proposed_for_review`. A proposal with all declared inputs still requires
artifact validation, backend availability checks, scientific review and the
existing execution authorization flow. Existing workflow execution and intent
compilation interfaces remain responsible for their respective operations.
