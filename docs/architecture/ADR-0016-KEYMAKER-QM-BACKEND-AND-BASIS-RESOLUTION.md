# ADR-0016 — Keymaker QM backend and atomic-basis resolution

## Decision

The user may select an electronic-structure backend explicitly or choose
`auto`.  In the latter case Keymaker ranks only verified adapters configured on
the local workstation or on an enabled remote machine.  The ranking considers
the requested method, the required derivative, whether that derivative is
analytical or numerical, basis/ECP compatibility and the current MATRIX
efficiency policy.  The selected backend and the complete candidate audit are
represented by `matrix.keymaker.qm_selection.v1`; a suggestion is therefore an
inspectable decision, not an opaque language-model guess.

The registry describes tested MATRIX adapters, not every feature advertised
by the upstream program.  It can therefore record an installed but unvalidated
adapter as non-suggestible.  If no exact combination is available, Keymaker
first looks for the same method on another configured backend and then ranks
nearby methods that provide the requested derivative.  Such a record has
`status=alternative` and `requires_confirmation=true`: changing method or
backend is never silent and cannot cross the execution gate without explicit
scientific confirmation.  ADR-0017 and `schemas/qm-selection-v1.schema.json`
freeze this boundary.

When the user supplies an orbital-basis name, Keymaker queries the official
[Basis Set Exchange](https://www.basissetexchange.org) read-only API and asks
for the serializer of the selected code.  Current mappings are:

| MATRIX backend | Basis Set Exchange format |
|---|---|
| GDV, Gaussian 16, Gaussian-compatible | `gaussian94` |
| ORCA | `orca` |
| Molpro | `molpro` |
| CFOUR | `cfour` |
| PySCF | `psi4` (PySCF-compatible text) |
| Psi4 | `psi4` (registered; execution adapter not yet suggestible) |
| eT | `gaussian94`, normalized as an eT/Libint `.g94` file |

The response is restricted to the elements in the molecular input and is
stored below `inputs/basis_sets/`.  Beside it Keymaker writes a
`matrix.keymaker.basis_set.v1` manifest containing the exact URL, BSE format,
requested version, element set, UTC retrieval time and SHA-256 checksum.
An identical verified request reuses the local artifact.

xTB has no user-selected Gaussian orbital basis.  eT reads external Gaussian94
files through Libint: Keymaker removes trailing whitespace, verifies complete
element blocks, writes `<basis>.g94`, and supplies its directory to
`eT_launch.py -basis`.  For remote jobs the file is copied into the isolated
job directory before launch. MRCC currently retains its native named-basis
contract because Basis Set Exchange does not expose a dedicated serializer.
Keymaker reports this limitation explicitly and never silently substitutes
another program's syntax.

## Trust and confirmation boundary

Capability inspection and BSE download are read-only preparation steps.  The
resolved backend, method, derivative mode, basis, ECP requirement, execution
host, recommendation reason and basis artifact are shown before the existing
explicit authorization for a potentially costly calculation.  Explicit user
choices are preserved when compatible.  If they are not, Keymaker records
alternatives and stops before execution rather than silently changing the
scientific request.

## Extension rule

A new backend becomes suggestible only after its MATRIX adapter declares the
relevant method/derivative contract and, when applicable, a verified BSE
serializer.  Merely installing an executable is not enough to advertise a
scientific capability.
