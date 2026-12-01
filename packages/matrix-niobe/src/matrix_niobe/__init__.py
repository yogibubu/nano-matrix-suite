"""Generic MATRIX inspection, projection and reporting services."""

from .analysis import inspect_array, pca_report, write_json_report
from .validation import validate_artifact_payload, validate_matrix, validate_report_file
from .reports import summarize_reports
from .catalog import catalog_artifacts
from .compare import compare_arrays
from .io import iter_array_blocks
from .schema_registry import KNOWN_SCHEMAS, schema_status
from .dashboard import write_dashboard
from .visualization import plot_pca
from .workflows import build_workflow_plan

__all__ = ["inspect_array", "pca_report", "write_json_report", "validate_artifact_payload", "validate_report_file", "validate_matrix", "summarize_reports", "catalog_artifacts", "compare_arrays", "iter_array_blocks", "KNOWN_SCHEMAS", "schema_status", "write_dashboard", "plot_pca", "build_workflow_plan"]
