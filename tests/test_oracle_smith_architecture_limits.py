from __future__ import annotations

import ast
from pathlib import Path


REPOSITORY = Path(__file__).resolve().parents[1]


def _function_lines(path: Path, name: str) -> int:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    matches = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name
    ]
    assert len(matches) == 1
    node = matches[0]
    assert node.end_lineno is not None
    return node.end_lineno - node.lineno + 1


def test_oracle_perception_pipeline_stays_split_by_responsibility() -> None:
    source = (
        REPOSITORY
        / "packages/matrix-oracle/src/matrix_oracle/perception_robustness.py"
    )

    assert _function_lines(source, "perceive_oracle_state") <= 150
    assert _function_lines(source, "_perception_signature_bundle") <= 100
    assert _function_lines(source, "_finalize_perception_state") <= 100


def test_smith_runtime_pipeline_stays_split_by_phase() -> None:
    source = (
        REPOSITORY
        / "packages/matrix-smith/src/matrix_smith/runtime/gicforge_python.py"
    )

    assert _function_lines(source, "build_gicforge_python_model") <= 250
    assert _function_lines(source, "_initial_gicforge_selection") <= 120
    # Includes the complete ORACLE-owned cage/face handoff introduced with SH.
    assert _function_lines(source, "_fortran_like_primitive_blocks") <= 550
    assert _function_lines(source, "_fortran_like_torsion_blocks") <= 120
    assert _function_lines(source, "_fortran_like_out_of_plane_block") <= 80
