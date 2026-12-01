# ADR-0028: nano-Matrix is the public project name

## Status

Accepted.

## Decision

The integrated project, desktop application, documentation, manuscripts and
user-facing reports use **nano-Matrix** as the public name. KEYMAKER is the
conversational and menu-driven orchestrator within nano-Matrix.

Existing distribution names, Python imports, commands, schemas, environment
variables and persisted project records retain their `matrix-*`, `matrix_*` and
`MATRIX_*` identifiers. They are compatibility contracts rather than the
preferred public brand and are not renamed without a separately versioned
migration.

New scientific components use their public nano-Matrix tool name in menus and
reports while retaining a `matrix-*` package name. This rule applies to SERAPH
and to future components.

## Consequences

- User-visible prose says nano-Matrix.
- KEYMAKER remains the workflow router and does not absorb scientific
  ownership from component packages.
- Existing installations, scripts and serialized artifacts remain valid.
- A future identifier migration, if desired, must include aliases, schema
  versioning and a deprecation interval; it is outside this branding decision.
