# ADR-0033: ZAFF canonical naming and compatibility boundary

Status: accepted

## Decision

The resident force-field family is named **ZAFF**, meaning **Zoomable
Asymptotically-Correct Force Field**. Its only package, import namespace and
artifact prefix are respectively `matrix-zaff`, `matrix_zaff` and
`matrix.zaff.*`.

ARCHITECT remains the sole constructor, fitter and serializer. ZAFF remains
the sole resident evaluator. Renaming does not move scientific ownership and
does not introduce an alternative implementation.

## Compatibility

Historical schema identifiers may enter the current implementation only
through `matrix_zaff.compatibility.normalize_legacy_zaff_payload`. The adapter
is recursive, read-only and limited to schema-prefix normalization. It does
not translate backend names, Python imports, environment variables, commands
or output paths.

All writers emit current `matrix.zaff.*` schemas. New artifacts, filenames,
commands and configuration must never use the retired namespace. The
compatibility adapter is the only source file allowed to contain that schema
prefix.

## Portability

The Python implementation is the common fallback on every supported node.
The optional extension is `matrix_zaff._zaff_native` and is built from the
same source on supported macOS ARM64, macOS x86_64 and Linux x86_64 systems.
Architecture or backend availability may change execution capability, never
the ZAFF scientific contract or artifact schema.
