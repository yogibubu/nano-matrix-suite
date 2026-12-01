# ADR-0017 — Keymaker v1 general scientific contract

## Status

Accepted for Keymaker v1.

## Scope

The eT study is a completed proof of concept.  Keymaker v1 is backend-neutral
and must use the same contract for every verified electronic-structure adapter.
It is an orchestrator and an auditable decision layer; it does not contain a
second implementation of any scientific algorithm.

## Mandatory sequence

Every scientific project crosses the following boundaries in order:

1. **Chemical request.**  The original user wording and the four explicit
   interview fields are preserved.
2. **Typed intent.**  The request is compiled to
   `matrix.keymaker.intent.v1`.  An incomplete or ambiguous intent cannot create
   a plan, and this object always contains `execution_authorized=false`.
3. **Reviewed plan.**  A resolved intent creates `matrix.workflow.v1`.  The
   plan names scientific owners, dependencies, required inputs, expected
   artifacts, resources and confirmation policies.
4. **Capability resolution.**  A QM request is resolved against the single
   registry in `matrix_qm.resources` and serialized as
   `matrix.keymaker.qm_selection.v1`.  Installation alone does not establish a
   scientific capability: an adapter must have a verified MATRIX contract.
5. **Explicit authorization.**  Local costly work, remote access, VPN access
   and any proposed change of method or backend require the appropriate user
   confirmation.  Intent compilation and conversational text can never grant
   authorization.
6. **Execution and monitoring.**  A job executor consumes the reviewed plan;
   monitoring records status without changing scientific meaning.  Process
   exit status is not scientific validation.
7. **Validated result.**  Completion requires the versioned artifacts and
   scientific gates declared by the plan.  The conversational narrator sees
   only compact validated metadata, never an untracked numerical payload.

The persistent records are therefore the request/intent, workflow plan, QM
resolution where applicable, authorization/event record, job record and final
artifact manifest.  GUI and CLI are clients of these same records.

## General QM resolution

The registry distinguishes energy support, analytical gradients, analytical
Hessians, numerical-derivative fallbacks, Basis Set Exchange serialization,
ECP status, execution locations, licensing and hardware notes.  It describes
the tested MATRIX adapter, not every feature advertised by the upstream code.

For a requested method/property/derivative combination, Keymaker applies this
order:

1. preserve the method and use an explicitly selected compatible backend;
2. preserve the method and select another configured backend with the exact
   requested derivative;
3. when allowed by policy, preserve the method and use a recorded numerical
   derivative;
4. if the exact combination is unavailable, rank scientifically nearby
   methods that provide it.

Steps 1--3 are exact resolutions.  Step 4 is only a proposal.  The serialized
selection has `status=alternative` and `requires_confirmation=true`; no caller
may execute it as the original request.  Alternatives state whether the
derivative is analytical or numerical and whether method, backend or both
would change.

If an ECP is required, only adapters with a verified ECP contract are eligible.
An unavailable or unverified ECP path is never replaced silently by an
all-electron calculation.

## Compatibility

The selection record is frozen by
`schemas/qm-selection-v1.schema.json`, while the single registry itself is
frozen by `schemas/qm-capability-registry-v1.schema.json`.  New optional backend capabilities may
be added to v1, but changing the authorization boundary, silently substituting
a method, or changing the meaning of an existing field requires a new schema
identifier.
