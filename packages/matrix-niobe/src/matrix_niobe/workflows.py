"""Declarative plans consumed by KEYMAKER; no scientific execution lives here."""
from __future__ import annotations


def build_workflow_plan(operation: str = "pca") -> dict[str, object]:
    plans = {
        "inspect": ("niobe inspect", "matrix.niobe.array_inspection.v1"),
        "pca": ("niobe pca", "matrix.niobe.pca.v1"),
        "report": ("niobe report", "matrix.niobe.report.v1"),
    }
    if operation not in plans: raise ValueError(f"unsupported NIOBE operation: {operation}")
    command, output = plans[operation]
    return {"schema": "matrix.niobe.workflow.v1", "package": "matrix-niobe",
            "operation": operation, "command": command, "produced_artifact": output,
            "execution_owner": "keymaker"}
