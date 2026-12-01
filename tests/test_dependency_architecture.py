"""Release gates for the MATRIX package dependency architecture."""

from types import SimpleNamespace

from tools.audit.check_package_dependencies import _audit
from tools.audit import verify_isolated_package_imports


def test_package_dependencies_are_declared_and_import_time_graph_is_acyclic() -> None:
    audit = _audit()

    assert audit["package_count"] == 45
    assert "matrix-numerics" in audit["packages"]
    assert "matrix-turbomole" in audit["packages"]
    assert audit["undeclared_edges"] == []
    assert audit["declared_cycles"] == []
    assert audit["import_cycles"] == []
    assert audit["eager_import_edge_count"] > 0
    assert audit["lazy_import_edge_count"] > 0


def test_isolated_import_gate_disables_bytecode(monkeypatch) -> None:
    commands: list[list[str]] = []

    def completed(command, **_kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(verify_isolated_package_imports.subprocess, "run", completed)

    assert verify_isolated_package_imports.main(["--package", "matrix-numerics"]) == 0
    assert len(commands) == 1
    assert commands[0][1:3] == ["-B", "-I"]
