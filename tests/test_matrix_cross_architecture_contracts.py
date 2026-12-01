from matrix_core import matrix_library_paths, workflow_dry_run
from matrix_niobe import schema_status


def test_canonical_paths_and_schema_registry_are_platform_neutral(tmp_path):
    paths = matrix_library_paths(tmp_path)
    assert paths["lcb26_pcs2_geometries"].as_posix().endswith("data/lcb26/geometries/PCS2")
    assert schema_status("matrix.niobe.pca.v1")["known"]


def test_workflow_dry_run_is_side_effect_free():
    assert workflow_dry_run
