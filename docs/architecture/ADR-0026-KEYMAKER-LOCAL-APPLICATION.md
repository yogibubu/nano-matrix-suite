# ADR-0026 — KEYMAKER local application

## Status

Accepted for incremental implementation.

## Context

The original Keymaker front end is a Qt window that exposes the conversational
interview, workflow catalog, plan, execution forms and project controls in one
vertical surface.  The scientific contracts are sound, but the presentation
resembles a configuration dialog rather than a persistent scientific
assistant.

MELVIL demonstrates the desired interaction model: a locally served
application with a stable identity panel, a conversation-first workspace,
small top-level modes, visible state and progressive disclosure.

## Decision

The public application is named **KEYMAKER** (Italian: **il Fabbricante di
Chiavi**).  The name describes its role as the bridge from a scientific
problem to the algorithms that can solve it.  KEYMAKER becomes a local browser
application backed directly by the existing
Python orchestration layer.

- `matrix_gui.keymaker.KeymakerSession` remains the sole owner of conversation,
  intent compilation, project creation and persisted workflow state.
- Existing workflow controllers remain the sole owners of scientific
  execution and validation.
- A loopback-only HTTP service exposes a small JSON presentation API and
  packaged static assets.  It contains no scientific algorithms.
- The initial application modes are **Conversation**, **Workflow** and
  **System**.  Calculation controls are revealed only after the workflow plan
  makes them relevant.
- Every state-changing request requires a per-process random token obtained
  from a same-origin bootstrap response.  No CORS permission is emitted.
- The Qt front end remains available during migration and as a diagnostic
  fallback; serialized projects and workflow contracts are shared.

KEYMAKER and LIBRARIAN implement the shared
`matrix-assistant-shell-v1` interaction contract: the same hierarchy,
conversation layout, contextual actions, composer and progressive disclosure.
Their accent colours remain distinct—cyan for KEYMAKER and green for
LIBRARIAN—without changing equivalent operations or navigation patterns.

The existing `KeymakerSession` class and `matrix.keymaker.*` serialized schemas
remain compatibility identifiers during migration.  They are not the public
application name and may change only through an explicit schema migration.

## Application boundary

The local API may:

1. inspect the configured MATRIX capability profile;
2. create or resume a `KeymakerSession`;
3. accept conversational answers;
4. return the workflow catalog, current plan and persisted transcript;
5. request existing workflow controllers after the same confirmation gates
   used by Qt and CLI.

It may not infer scientific output, bypass confirmation, modify workflow
readiness, or treat process completion as scientific success.

## Delivery

The first increment provides the application shell, conversation, project
resume, workflow plan and system status.  Subsequent increments move the
existing executable workflow panels behind typed API endpoints.  `matrix-run`
then launches the local application by default, while `matrix-gui` retains the
Qt fallback until feature parity is verified.
