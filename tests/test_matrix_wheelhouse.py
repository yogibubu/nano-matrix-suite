from __future__ import annotations

from pathlib import Path
import zipfile

import pytest

from tools.build import build_matrix_wheelhouse


def _write_wheel(path: Path, members: tuple[str, ...]) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for member in members:
            archive.writestr(member, b"test")
    return path


def test_wheel_distribution_normalizes_python_wheel_name(tmp_path: Path) -> None:
    wheel = tmp_path / "matrix_zaff-0.1.0rc8-cp312-cp312-macosx_11_0_arm64.whl"

    assert build_matrix_wheelhouse._wheel_distribution(wheel) == "matrix-zaff"
    assert build_matrix_wheelhouse.WHEELHOUSE_SCHEMA == "matrix.wheelhouse.v3"
    assert build_matrix_wheelhouse._normalized_operating_system("Darwin") == "macos"
    assert build_matrix_wheelhouse._normalized_architecture("aarch64") == "arm64"


def test_build_toolchain_is_exactly_locked() -> None:
    lock = (Path.cwd() / build_matrix_wheelhouse.BUILD_TOOLCHAIN_LOCK).read_text(encoding="utf-8")

    assert "setuptools==84.0.0" in lock
    assert "wheel==0.48.0" in lock
    assert "numpy==2.3.5" in lock
    assert not any(
        operator in line
        for line in lock.splitlines()
        if line and not line.startswith("#")
        for operator in (">=", "~=", "*")
    )


def test_native_wheel_must_contain_its_required_extension(tmp_path: Path) -> None:
    wheel = _write_wheel(
        tmp_path / "matrix_zaff-0.1.0rc8-cp311-cp311-linux_x86_64.whl",
        ("matrix_zaff/native_kernels.py",),
    )

    with pytest.raises(RuntimeError, match="missing required native extension"):
        build_matrix_wheelhouse._validate_wheel_contents(
            wheel,
            required_native_extension="matrix_zaff/_zaff_native",
        )


def test_native_wheel_records_compiled_extension(tmp_path: Path) -> None:
    extension = "matrix_zaff/_zaff_native.cpython-312-darwin.so"
    wheel = _write_wheel(
        tmp_path / "matrix_zaff-0.1.0rc8-cp312-cp312-macosx_11_0_arm64.whl",
        ("matrix_zaff/native_kernels.py", extension),
    )

    assert build_matrix_wheelhouse._validate_wheel_contents(
        wheel,
        required_native_extension="matrix_zaff/_zaff_native",
    ) == (extension,)


def test_wheel_rejects_python_cache_artifacts(tmp_path: Path) -> None:
    wheel = _write_wheel(
        tmp_path / "matrix_core-0.1.0rc8-py3-none-any.whl",
        ("matrix_core/__pycache__/version.pyc",),
    )

    with pytest.raises(RuntimeError, match="Python cache artifacts"):
        build_matrix_wheelhouse._validate_wheel_contents(wheel)


def test_project_staging_does_not_mutate_editable_native_extensions(tmp_path: Path) -> None:
    project = tmp_path / "source" / "matrix-demo"
    package = project / "src" / "matrix_demo"
    package.mkdir(parents=True)
    source = package / "kernel.py"
    source.write_text("VALUE = 1\n", encoding="utf-8")
    native = package / "_demo_native.cpython-313-darwin.so"
    native.write_bytes(b"editable-native")
    cache = package / "__pycache__"
    cache.mkdir()
    (cache / "kernel.pyc").write_bytes(b"cache")
    build_product = project / "build" / "temporary.txt"
    build_product.parent.mkdir()
    build_product.write_text("temporary", encoding="utf-8")

    staged = build_matrix_wheelhouse._stage_project(project, tmp_path / "staging")

    assert source.read_text(encoding="utf-8") == "VALUE = 1\n"
    assert native.read_bytes() == b"editable-native"
    assert (staged / "src/matrix_demo/kernel.py").is_file()
    assert not (staged / "src/matrix_demo/_demo_native.cpython-313-darwin.so").exists()
    assert not (staged / "src/matrix_demo/__pycache__").exists()
    assert not (staged / "build").exists()
