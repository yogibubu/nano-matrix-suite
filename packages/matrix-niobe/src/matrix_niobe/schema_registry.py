"""Small local registry of MATRIX artifact schemas."""
from __future__ import annotations

KNOWN_SCHEMAS = frozenset({
    "matrix.niobe.array_inspection.v1", "matrix.niobe.pca.v1", "matrix.niobe.artifact_catalog.v1", "matrix.niobe.artifact_comparison.v1", "matrix.niobe.artifact_validation.v1", "matrix.cypher.descriptor_outliers.v1", "matrix.cypher.descriptor_correlations.v1", "matrix.keymaker.workflow_dry_run.v1", "matrix.oracle.population_cache_validation.v1", "matrix.architect.zaff_level_consistency.v1", "matrix.architect.provenance_graph.v1",
})

def schema_status(schema: object) -> dict[str, object]:
    value = str(schema) if schema is not None else ""
    return {"schema": value, "known": value in KNOWN_SCHEMAS, "namespace_valid": value.startswith("matrix.")}
