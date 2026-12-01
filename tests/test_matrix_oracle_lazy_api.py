from __future__ import annotations

import json
import subprocess
import sys


def test_oracle_import_keeps_heavy_optional_modules_lazy() -> None:
    command = (
        "import json, sys, matrix_oracle; "
        "print(json.dumps({'exports': len(matrix_oracle.__all__), "
        "'unique': len(set(matrix_oracle.__all__)), "
        "'numpy': 'numpy' in sys.modules, 'scipy': 'scipy' in sys.modules, "
        "'fragments': 'matrix_fragments' in sys.modules}))"
    )
    result = subprocess.run(
        [sys.executable, "-c", command],
        check=True,
        capture_output=True,
        text=True,
    )

    payload = json.loads(result.stdout)
    assert payload["exports"] == payload["unique"]
    assert payload["exports"] >= 290
    assert payload["numpy"] is False
    assert payload["scipy"] is False
    assert payload["fragments"] is False


def test_every_oracle_public_export_resolves() -> None:
    import matrix_oracle

    missing = [name for name in matrix_oracle.__all__ if not hasattr(matrix_oracle, name)]
    assert missing == []
    assert (
        matrix_oracle.LCB26_EXPLOITATION_CATALOG_SCHEMA
        == "matrix.oracle.lcb26_exploitation_catalog.v1"
    )
