# ADR-0011: ORACLE owns redundant primitives and accuracy-ladder refinements

Status: accepted

## Decision

ORACLE owns the geometry-local redundant primitive coordinates and the
corresponding Wilson B matrix. It serializes them in `#PRIMITIVES` under
`matrix.xyz.primitives.v2`. The `matrix.xyz.primitives.v1` and older
ORACLE-namespaced schemas are migration input
only and are not emitted as aliases. SMITH consumes
and validates this state, then constructs the non-redundant, typed and
symmetry-adapted SONIC model. Ring-puckering combinations, semantic protected
rows, fragment exponential-map coordinates, pseudo-bond policy, rank reduction
and SALC construction remain SMITH responsibilities.

The same ORACLE primitive layer supports geometry refinements. Force-field
construction belongs exclusively to ARCHITECT/ZAFF. Public structural-improvement naming follows the accuracy ladder of the
JCP_IS1 manuscript:

- `CORE_VALENCE` is transversal to the valence ladder. It can be attached from
  L0 onward and is retained when the valence rung is promoted.
- `BL1_CONJUGATION` and `PL1_SELECTED_PAIR` are empirical refinements of an L1
  valence baseline. The API rejects their attachment to L0, PL2, L2 or L3.
- historical BDPCS names remain only in compatibility readers, legacy fixtures
  and provenance. They are not names for the new ORACLE layer.

ORACLE evaluates a primitive target and performs the local Cartesian
reconstruction. LINK still owns an optimization or scan loop; SMITH still owns
the SONIC representation used by those loops.

## Contract

`#PRIMITIVES` stores the ordered primitive definitions, values at the reference
geometry, Cartesian-geometry fingerprint, Wilson-matrix dimensions, rank and B
fingerprint. The numerical B matrix is recomputed from the frozen definitions
at a new geometry instead of being copied as a stale dense block.

SMITH records `PRIMITIVE_SOURCE ORACLE_CONTRACT` and the schema/B fingerprint in
`#GIC`. Old saved states without `#PRIMITIVES` remain readable through the
explicit `LEGACY_RECONSTRUCTED` path.

## Consequences

This removes duplicate ownership of the local coordinate layer, lets topology
and correction models use the same primitives, and preserves SMITH's distinct
scientific contribution: constructing SONIC from a redundant source space.
