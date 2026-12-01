# ADR-0006: Validation Gate Before SMITH

Date: 2026-06-26

## Status

Accepted

## Context

After ORACLE import has imported a molecule and ORACLE perception has determined
symmetry, built topology, saved synthons and optionally planned fragments, the
molecule should be validated before downstream scientific tools examine it.
ORACLE also constructs the ordered redundant primitives and their Wilson B
matrix after topology is frozen.

SMITH is the first major post-validation coordinate tool. It constructs
non-redundant SONIC coordinates, optionally symmetrizes them and writes frozen
coordinate sections for MORPHEUS, TRINITY, Gaussian writers and later
workflows.

## Decision

`matrix-chem` owns `#VALIDATION` with schema `oracle.xyz.validation.v1`.

Validation consumes the existing enriched XYZ state:

- ordinary XYZ block;
- `#SYMMETRY`;
- `#TOPOLOGY`;
- `#SYNTHONS`;
- `#PRIMITIVES` (definitions, reference values and B-matrix fingerprints);
- optional `#FRAGMENTS`.

It writes `STATUS PASS`, `WARN` or `FAIL` plus diagnostic messages. It does not
recompute topology or synthons.

SMITH (`matrix-smith` for compatibility) must require `#VALIDATION` with
`STATUS PASS` before writing `#GIC` or `#SYCART`. Planned coordinate sections
are allowed before the full SMITH/SONIC algorithm is migrated, but they must record dependencies and
symmetrization intent. For new ORACLE states SMITH consumes `#PRIMITIVES`
rather than rebuilding ordinary stretches, bends, torsions and out-of-plane
rows. A compatibility reader may reconstruct those rows only for historical
states that predate this contract, and must label that route explicitly.

## Initial Commands

```bash
matrix validate molecule.xyzin
matrix gicforge plan molecule.xyzin --symmetrize --sycart
```

## Consequences

- Downstream tools do not inspect raw geometry or topology directly before the
  molecule passes validation.
- If Avogadro edits the XYZ block, dependent sections must be regenerated:
  `#TOPOLOGY`, `#SYNTHONS`, `#PRIMITIVES`, `#FRAGMENTS`, `#VALIDATION`, `#GIC`
  and `#SYCART`.
- Future robust validation can add geometry hashes and more chemical
  diagnostics without changing the gate shape.
