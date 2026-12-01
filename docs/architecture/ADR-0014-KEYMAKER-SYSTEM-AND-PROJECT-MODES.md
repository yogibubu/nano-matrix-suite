# ADR-0014 — Keymaker system and project modes

## Status

Accepted for the working prototype.

## Decision

Keymaker has two explicit runtime roles:

1. `matrix-build` invokes first-install **system mode**. It installs the local
   MATRIX packages, then discovers and asks for the MATRIX
   and project roots, external QM engines, molecular graphics programs, and
   local or remote machines with resource limits. It persists the result as a
   versioned, reviewable capability profile and generated shell exports. It
   then stops; it never creates or starts a scientific project.
2. `matrix-gui` invokes graphical **project mode**. It loads the capability profile,
   conducts a conversational scientific interview, creates a named auditable
   project directory and guides the user through the workflow contract. It
   always opens Keymaker.
3. `matrix-cli` invokes terminal **project/command mode**. Keymaker asks what the
   user wants and reviews every explicit CLI action before execution.

`matrix-set` only loads the saved environment; `matrix-run` is retained as a
compatibility alias for `matrix-gui`.

The internal `matrix-runtime-set` function loads the established environment
for launches and maintenance commands without recursively invoking the system
interview.

## Rationale

This makes conversational AI a runtime interoperability layer, not merely a
text- or code-generation aid. The same avatar translates user intent into
explicit configuration and workflow state, while the scientific components
retain ownership of calculations and validation. The capability profile makes
availability and resource limits inspectable instead of allowing the assistant
to assume them.

## Safety and scope

The prototype may discover executables and write MATRIX-owned configuration,
but it does not install, license or claim access to external software. Remote
machines are recorded only from user input. Expensive or remote execution
still requires the confirmation gates defined by ADR-0013.
