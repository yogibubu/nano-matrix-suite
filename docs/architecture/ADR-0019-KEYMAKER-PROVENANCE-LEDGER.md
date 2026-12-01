# ADR-0019 — Keymaker project provenance ledger

## Status

Accepted for Keymaker v1.

## Decision

Every project created by Keymaker owns one append-only event ledger at
`state/keymaker-provenance.jsonl`.  The event schema is
`matrix.keymaker.provenance.event.v1`; its machine-readable JSON Schema is
distributed with `matrix-core`.

The ledger records orchestration provenance, not a second copy of the
scientific data.  Coordinates, Hessians, trajectories and electronic-structure
results remain in their native artifacts and run manifests.  A provenance
event refers to an artifact by project-relative path, declared schema, byte
size and SHA-256 digest.

The v1 event vocabulary covers:

- project, intent, workflow and environment creation;
- QM backend/method resolution and whether an alternative needs confirmation;
- authorization requested, granted or denied;
- job queued, running, completed, failed, cancelled or restarted;
- artifact registration and workflow completion or failure.

Every event has a monotonic sequence, stable event identifier, UTC timestamp,
project identifier, actor, subject and JSON payload.  It also contains the hash
of the preceding event and its own hash over canonical JSON.  File locking
serializes concurrent local job updates on the supported macOS and Linux
platforms.  `ProvenanceLedger.verify()` detects edits, deleted intermediate
events, reordering and a broken chain.

## Trust and authorization boundary

The ledger is evidence, not authority.  Replaying it never executes a command
and an intent event never grants execution permission.  User authorization is
stored as a separate event after the prepared backend, method, basis and
execution location have been shown.  A rejected request is recorded without
starting a backend or opening a remote connection.

Keymaker currently uses its deterministic Python language compiler by default.
If a guarded AI proposal provider is introduced later, the proposal origin and
the deterministic validation result can be recorded without changing the
authorization boundary.

## Restart contract

A restart appends `job.restarted`; it does not alter the original job events.
The new run continues with its own queued/running/final events and references
the new run manifest.  Consequently failed attempts and their artifacts remain
auditable.  Existing scientific restart caches and manifests retain ownership
of domain-specific details.

## Compatibility

Legacy workspaces acquire a ledger when their next job is submitted.  The
project manifest points to the ledger for newly created projects.  Run
manifests remain independently consumable, so scientific tools do not depend
on Keymaker and do not need to duplicate this orchestration layer.
