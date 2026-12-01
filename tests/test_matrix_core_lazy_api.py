from __future__ import annotations

import json
import subprocess
import sys


def test_matrix_core_import_keeps_scientific_modules_lazy() -> None:
    command = (
        "import json, sys, matrix_core; "
        "print(json.dumps({'exports': len(matrix_core.__all__), "
        "'unique': len(set(matrix_core.__all__)), "
        "'numpy': 'numpy' in sys.modules, "
        "'workflow': 'matrix_core.workflow' in sys.modules, "
        "'intent': 'matrix_core.intent' in sys.modules}))"
    )
    result = subprocess.run(
        [sys.executable, "-c", command],
        check=True,
        capture_output=True,
        text=True,
    )

    payload = json.loads(result.stdout)
    assert payload["exports"] == payload["unique"]
    assert payload["exports"] >= 350
    assert payload["numpy"] is False
    assert payload["workflow"] is False
    assert payload["intent"] is False


def test_every_matrix_core_public_export_resolves() -> None:
    import matrix_core

    missing = [name for name in matrix_core.__all__ if not hasattr(matrix_core, name)]
    assert missing == []
