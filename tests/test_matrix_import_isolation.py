from __future__ import annotations

from pathlib import Path
import sys
import os
import subprocess

from tools.audit.check_matrix_import_isolation import audit_import_origins


ROOT = Path(__file__).resolve().parents[1]


def test_representative_matrix_imports_resolve_inside_checkout():
    origins = audit_import_origins(
        ROOT,
        (
            "matrix_core",
            "matrix_chem",
            "matrix_engines",
            "matrix_qm",
            "matrix_switch",
            "matrix_xtb",
        ),
    )

    assert origins == {}


def test_import_isolation_reports_module_from_another_root(tmp_path, monkeypatch):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "matrix_foreign_test.py").write_text("VALUE = 1\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(outside))
    sys.modules.pop("matrix_foreign_test", None)

    offenders = audit_import_origins(ROOT, ("matrix_foreign_test",))

    assert offenders["matrix_foreign_test"] == (outside / "matrix_foreign_test.py").resolve()
    sys.modules.pop("matrix_foreign_test", None)


def test_reference_launcher_ignores_foreign_pythonpath(tmp_path):
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "matrix_core.py").write_text('raise RuntimeError("foreign MATRIX imported")')
    environment = dict(os.environ, PYTHONPATH=str(foreign), MATRIX_REFERENCE_PYTHON=sys.executable)
    result = subprocess.run(
        [str(ROOT / "scripts/reference-python"),
         str(ROOT / "tools/audit/check_matrix_import_isolation.py"),
         "--expected-root", str(ROOT), "--module", "matrix_core"],
        env=environment, cwd=tmp_path, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
