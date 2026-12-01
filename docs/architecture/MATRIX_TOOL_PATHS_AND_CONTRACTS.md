# MATRIX tool paths and contracts

Keymaker resolves paths through `matrix_core.matrix_library_paths()`; tools do
not hard-code machine-specific locations.

| Domain | Canonical path | Contract owner | Main schemas |
|---|---|---|---|
| LCB26 PL2 geometries | `data/lcb26/geometries/PL2` | LINK | geometry cache v1 |
| LCB26 PCS2 geometries | `data/lcb26/geometries/PCS2` | LINK | geometry cache v1 |
| LCB26 electronic records | `data/lcb26/enriched` | ORACLE/ARCHITECT | unified electronic reference v1 |
| ORACLE caches | `data/oracle/cache` | ORACLE | population calculation v1 |
| ARCHITECT provenance | `data/architect/provenance` | ARCHITECT | provenance graph v1 |
| CYPHER diagnostics | `data/cypher/diagnostics` | CYPHER | clustering/diagnostic schemas |
| NIOBE reports | `data/niobe/reports` | NIOBE | inspection/PCA/report schemas |
| Keymaker runs | `runs` | MATRIX Core | workflow v1 |

The same serialized contracts are valid on Linux x86_64, macOS x86_64 and
macOS ARM64. Native executors may differ, but paths, schemas, hashes and
validation rules do not. LCB25 is promoted into LCB26 as dataset `PCS2`; it is
not a separate consumer-visible library.
