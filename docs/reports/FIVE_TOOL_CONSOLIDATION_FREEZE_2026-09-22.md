# Five-tool consolidation freeze — 2026-09-22

This report freezes the starting point for consolidating SWITCH, ORACLE,
SMITH, APOC, and LINK behind KEYMAKER. The machine-readable inventory is
`config/consolidation/oracle-smith-link-switch-apoc-v1.json`.

## Scope and source state

The source baseline is commit `4470b0a6a6dce2f421576b22338525ab255916cd`.
The checkout already contained local modifications and generated/untracked
artifacts, so no integration branch, deletion, reset, commit, or host sync was
performed. Those files remain user-owned and are preserved.

| Tool | Python modules | Public exports | Schema constants | Canonical ownership |
| --- | ---: | ---: | ---: | --- |
| SWITCH | 17 | 52 | 9 | Parsing, normalized molecular graph, deterministic seed geometry |
| ORACLE | 83 | 323 | 39 | Perception, topology, atom mapping, primitive handoff |
| SMITH | 139 | 463 | 34 | SONIC/ONIC construction, symmetry and reactive-coordinate policy |
| APOC | 9 | 75 | 4 | Electronic state, observables, projection and state validation |
| LINK | 79 | 412 | 99 | Optimization policy, point evaluation and state-reuse schedule |

The large public surfaces are intentionally frozen before cleanup. Removal is
allowed only for entries explicitly classified in the duplicate map and after
their compatibility tests are transferred.

## Duplicate-code decisions

- APOC's `state_reuse` and `scf_adapters` are canonical. LINK's corresponding
  modules are import-only compatibility facades.
- SWITCH is canonical for SMILES and molecular-input interpretation.
  `matrix_link.smiles` remains only for legacy marked input during migration.
- `oracle_babel` is an unreferenced alias of the entire LINK package and is
  scheduled for removal.
- `matrix_oracle.sonic_contract_builder` is an ORACLE handoff compatibility
  frontend; SONIC construction policy belongs to SMITH.
- `matrix_smith.fallback_legacy` remains a read-only migration decoder and is
  forbidden in new construction paths.

## Frozen protocols

The freeze records SHA-256 for all eleven optimizer method manifests and the
three LINK initialization/optimizer protocol manifests. Tests recompute every
digest so a protocol change must be explicit and reviewed together with an
updated freeze record.

## Gate A result

All five packages import in one process. Their public export counts match the
freeze, manifests validate against their current loaders, and the focused
contract suite is the release gate for subsequent phases. Direct package CLIs
remain compatibility surfaces during consolidation; the supported user path
will be KEYMAKER.
