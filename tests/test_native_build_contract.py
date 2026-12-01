from __future__ import annotations

import ast
from pathlib import Path

from tools.build import native_build_contract
from tools.build.native_build_contract import (
    NATIVE_BUILD_PREREQUISITE_SCHEMA,
    REQUIRED_NATIVE_EXTENSIONS,
    inspect_native_build_prerequisites,
)


ROOT = Path(__file__).resolve().parents[1]


def _extension_optional_values(setup_path: Path) -> list[object]:
    tree = ast.parse(setup_path.read_text(encoding="utf-8"))
    values: list[object] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not isinstance(node.func, ast.Name) or node.func.id != "Extension":
            continue
        for keyword in node.keywords:
            if keyword.arg == "optional":
                values.append(ast.literal_eval(keyword.value))
    return values


def test_every_declared_native_extension_is_mandatory() -> None:
    assert set(REQUIRED_NATIVE_EXTENSIONS) == {
        "matrix-chem",
        "matrix-mifune",
        "matrix-zaff",
    }
    for distribution in REQUIRED_NATIVE_EXTENSIONS:
        setup_path = ROOT / "packages" / distribution / "setup.py"
        assert _extension_optional_values(setup_path) == [False]


def test_native_build_prerequisites_fail_when_python_header_is_missing(
    tmp_path: Path,
    monkeypatch,
) -> None:
    numpy_include = tmp_path / "numpy-include"
    (numpy_include / "numpy").mkdir(parents=True)
    (numpy_include / "numpy" / "arrayobject.h").write_text("", encoding="utf-8")
    monkeypatch.setattr(native_build_contract.sysconfig, "get_path", lambda _key: str(tmp_path))
    monkeypatch.setattr(native_build_contract.numpy, "get_include", lambda: str(numpy_include))
    monkeypatch.setattr(native_build_contract.sysconfig, "get_config_var", lambda _key: "c++")
    monkeypatch.setattr(native_build_contract.shutil, "which", lambda _name: "/usr/bin/c++")

    report = inspect_native_build_prerequisites(environ={})

    assert report["schema"] == NATIVE_BUILD_PREREQUISITE_SCHEMA
    assert report["qualified"] is False
    assert report["issues"] == [f"missing CPython development header: {tmp_path / 'Python.h'}"]


def test_source_installer_uses_the_canonical_native_preflight() -> None:
    shell = (ROOT / "scripts" / "matrix_env.sh").read_text(encoding="utf-8")
    install_body = shell.split("matrix-install-source() {", 1)[1].split("\n}", 1)[0]

    assert "matrix-check-native-build-prerequisites" in install_body
    assert "check_native_build_prerequisites" in shell
