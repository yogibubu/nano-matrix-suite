"""Canonical native-extension build contract for every MATRIX installer."""

from __future__ import annotations

import os
from pathlib import Path
import platform
import shlex
import shutil
import sys
import sysconfig
from typing import Mapping

NATIVE_BUILD_PREREQUISITE_SCHEMA = "matrix.native-build-prerequisites.v1"
REQUIRED_NATIVE_EXTENSIONS = {
    "matrix-chem": "matrix_chem/_chem_native",
    "matrix-mifune": "matrix_mifune/_mifune_native",
    "matrix-zaff": "matrix_zaff/_zaff_native",
}
NATIVE_EXTENSION_SUFFIXES = (".so", ".pyd", ".dylib")


def inspect_native_build_prerequisites(
    *,
    environ: Mapping[str, str] | None = None,
) -> dict[str, object]:
    """Inspect prerequisites once before any MATRIX native build starts."""
    import numpy


    environment = os.environ if environ is None else environ
    python_include = Path(sysconfig.get_path("include") or "").expanduser()
    numpy_include = Path(numpy.get_include()).expanduser()
    python_header = python_include / "Python.h"
    numpy_header = numpy_include / "numpy" / "arrayobject.h"
    compiler_setting = str(
        environment.get("CXX") or sysconfig.get_config_var("CXX") or ""
    ).strip()
    compiler_command = shlex.split(compiler_setting)[0] if compiler_setting else ""
    compiler_path = shutil.which(compiler_command) if compiler_command else None
    compiler_managed_by_platform = platform.system() == "Windows" and not compiler_setting

    issues: list[str] = []
    if not python_header.is_file():
        issues.append(f"missing CPython development header: {python_header}")
    if not numpy_header.is_file():
        issues.append(f"missing NumPy C API header: {numpy_header}")
    if not compiler_path and not compiler_managed_by_platform:
        description = compiler_command or "C++ compiler"
        issues.append(f"C++ compiler is unavailable: {description}")

    return {
        "schema": NATIVE_BUILD_PREREQUISITE_SCHEMA,
        "qualified": not issues,
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "operating_system": platform.system(),
        "architecture": platform.machine(),
        "python_header": str(python_header),
        "numpy_header": str(numpy_header),
        "compiler_command": compiler_command,
        "compiler_path": compiler_path or "",
        "issues": issues,
        "required_extensions": dict(REQUIRED_NATIVE_EXTENSIONS),
    }


__all__ = [
    "NATIVE_BUILD_PREREQUISITE_SCHEMA",
    "NATIVE_EXTENSION_SUFFIXES",
    "REQUIRED_NATIVE_EXTENSIONS",
    "inspect_native_build_prerequisites",
]
