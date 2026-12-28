#!/usr/bin/env python3
"""Build one coherent wheelhouse from a MATRIX monorepo checkout."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
import tempfile
import tomllib
import zipfile

try:
    from tools.build.native_build_contract import (
        NATIVE_EXTENSION_SUFFIXES,
        REQUIRED_NATIVE_EXTENSIONS,
    )
except ModuleNotFoundError:  # direct execution from tools/build
    from native_build_contract import (
        NATIVE_EXTENSION_SUFFIXES,
        REQUIRED_NATIVE_EXTENSIONS,
    )

WHEELHOUSE_SCHEMA = "matrix.wheelhouse.v3"
BUILD_TOOLCHAIN_LOCK = Path("config/python/matrix-build-toolchain.lock")


def _revision(root: Path) -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def _source_date_epoch(root: Path) -> str:
    return subprocess.check_output(
        ["git", "show", "-s", "--format=%ct", "HEAD"], cwd=root, text=True
    ).strip()


def _build_environment(root: Path) -> dict[str, str]:
    environment = os.environ.copy()
    environment.update(
        {
            "PYTHONHASHSEED": "0",
            "SOURCE_DATE_EPOCH": _source_date_epoch(root),
        }
    )
    return environment


def _wheel_build_environment(root: Path) -> dict[str, str]:
    environment = _build_environment(root)
    if sys.platform != "darwin":
        return environment

    def xcrun(*args: str) -> str:
        return subprocess.check_output(
            ["/usr/bin/xcrun", "--sdk", "macosx", *args], text=True
        ).strip()

    # A Conda interpreter's sysconfig can embed its own C++ include and
    # library paths in the default compiler and shared-link commands.
    # Build distributable wheels against the Apple SDK on either interpreter.
    cc = shlex.quote(xcrun("--find", "clang"))
    cxx = shlex.quote(xcrun("--find", "clang++"))
    environment.update(
        CC=cc,
        CXX=cxx,
        CFLAGS="-O2",
        CXXFLAGS="-O2",
        CPPFLAGS="",
        LDFLAGS="",
        LDSHARED=f"{cc} -bundle -undefined dynamic_lookup",
        LDCXXSHARED=f"{cxx} -bundle -undefined dynamic_lookup",
        SDKROOT=xcrun("--show-sdk-path"),
    )
    return environment


def _create_build_python(root: Path, directory: Path) -> Path:
    environment = _build_environment(root)
    subprocess.run([sys.executable, "-m", "venv", str(directory)], check=True, env=environment)
    python = directory / "bin" / "python"
    subprocess.run(
        [
            str(python),
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--no-deps",
            "--requirement",
            str(root / BUILD_TOOLCHAIN_LOCK),
        ],
        check=True,
        env=environment,
    )
    return python


def _toolchain_versions(python: Path) -> dict[str, str]:
    probe = (
        "import importlib.metadata as m,json;"
        "print(json.dumps({n:m.version(n) for n in "
        "('pip','build','packaging','pyproject_hooks','setuptools','wheel','numpy')},"
        "sort_keys=True))"
    )
    return json.loads(subprocess.check_output([str(python), "-c", probe], text=True))


def _normalized_operating_system(value: str) -> str:
    normalized = value.strip().casefold()
    return {"darwin": "macos", "mac": "macos"}.get(normalized, normalized)


def _normalized_architecture(value: str) -> str:
    normalized = value.strip().casefold().replace("-", "_")
    return {
        "aarch64": "arm64",
        "amd64": "x86_64",
        "x64": "x86_64",
    }.get(normalized, normalized)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _staging_ignore(directory: str, names: list[str]) -> set[str]:
    """Exclude local build products without mutating the source checkout."""

    ignored = {
        name
        for name in names
        if name in {"build", "dist", "__pycache__", ".ruff_cache"}
        or name.endswith(".egg-info")
        or name.endswith((".pyc", ".pyo"))
        or (name.startswith("_") and "_native" in name and name.endswith(NATIVE_EXTENSION_SUFFIXES))
    }
    return ignored


def _stage_project(project: Path, staging_root: Path) -> Path:
    """Copy one project into an isolated, cache-free build directory."""

    staged = staging_root / project.name
    shutil.copytree(project, staged, ignore=_staging_ignore)
    return staged


def _wheel_distribution(wheel: Path) -> str:
    return wheel.name.split("-", 1)[0].replace("_", "-").casefold()


def _validate_wheel_contents(
    wheel: Path,
    *,
    required_native_extension: str | None = None,
) -> tuple[str, ...]:
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        invalid = [
            name
            for name in names
            if "__pycache__" in Path(name).parts or name.endswith((".pyc", ".pyo"))
        ]
    if invalid:
        preview = ", ".join(invalid[:5])
        raise RuntimeError(f"Wheel {wheel.name} contains Python cache artifacts: {preview}")
    native_extensions = tuple(
        sorted(name for name in names if name.endswith(NATIVE_EXTENSION_SUFFIXES))
    )
    if required_native_extension and not any(
        name.startswith(required_native_extension + ".") for name in native_extensions
    ):
        raise RuntimeError(
            f"Wheel {wheel.name} is missing required native extension {required_native_extension}"
        )
    return native_extensions


def _validate_macos_linkage(wheel: Path, extensions: tuple[str, ...]) -> None:
    if not extensions:
        return
    with zipfile.ZipFile(wheel) as archive, tempfile.TemporaryDirectory(
        prefix="matrix-wheel-linkage-"
    ) as directory:
        binary = Path(directory) / "extension"
        for extension in extensions:
            binary.write_bytes(archive.read(extension))
            dependencies = subprocess.check_output(
                ["/usr/bin/otool", "-L", str(binary)], text=True
            )
            libraries = {
                line.strip().split(" (compatibility version ", 1)[0]
                for line in dependencies.splitlines()
                if " (compatibility version " in line
            }
            external = sorted(
                library for library in libraries
                if not library.startswith(("/usr/lib/", "/System/Library/"))
            )
            load_commands = subprocess.check_output(
                ["/usr/bin/otool", "-l", str(binary)], text=True
            )
            if external or "cmd LC_RPATH" in load_commands:
                raise RuntimeError(
                    f"{wheel.name}: {extension} has nonportable macOS linkage "
                    f"(external libraries: {external}, runtime search path: "
                    f"{'cmd LC_RPATH' in load_commands})"
                )


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Build all MATRIX package wheels once from the local monorepo."
    )
    parser.add_argument("output", type=Path, help="User-selected wheelhouse directory")
    parser.add_argument("--include-research", action="store_true",
                        help="Package research components while preserving their declared status")
    arguments = parser.parse_args()
    output = arguments.output.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"wheelhouse output must be empty: {output}")
    output.mkdir(parents=True, exist_ok=True)

    # The root pyproject is monorepo metadata rather than an importable Python
    # distribution.  Build only the actual package projects so setuptools
    # cannot discover runtime/output directories from the flat repository root.
    projects = sorted(
        path.parent
        for path in (root / "packages").glob("*/pyproject.toml")
        if arguments.include_research or tomllib.loads(path.read_text(encoding="utf-8"))
        .get("tool", {}).get("matrix", {}).get("release") is not False
    )
    root_version = tomllib.loads((root / "pyproject.toml").read_text())["project"]["version"]
    package_versions = {
        project.name: tomllib.loads((project / "pyproject.toml").read_text())["project"]["version"]
        for project in projects
    }
    if set(package_versions.values()) != {root_version}:
        raise RuntimeError(
            f"component versions differ from the canonical monorepo version: {package_versions}"
        )
    build_environment = _wheel_build_environment(root)
    with tempfile.TemporaryDirectory(prefix="matrix-wheelhouse-build-") as temporary_text:
        temporary_root = Path(temporary_text)
        staging_root = temporary_root / "source"
        build_python = _create_build_python(root, temporary_root / "toolchain")
        toolchain_versions = _toolchain_versions(build_python)
        for project in projects:
            staged_project = _stage_project(project, staging_root)
            subprocess.run(
                [
                    str(build_python),
                    "-m",
                    "build",
                    "--no-isolation",
                    "--wheel",
                    "--outdir",
                    str(output),
                    str(staged_project),
                ],
                check=True,
                env=build_environment,
            )

    wheels = sorted(output.glob("*.whl"))
    wheels_by_distribution: dict[str, Path] = {}
    for wheel in wheels:
        distribution = _wheel_distribution(wheel)
        if distribution in wheels_by_distribution:
            raise RuntimeError(f"duplicate wheel for {distribution}")
        wheels_by_distribution[distribution] = wheel
    expected_distributions = set(package_versions)
    if set(wheels_by_distribution) != expected_distributions:
        missing = sorted(expected_distributions - set(wheels_by_distribution))
        unexpected = sorted(set(wheels_by_distribution) - expected_distributions)
        raise RuntimeError(
            f"wheelhouse package mismatch; missing={missing}, unexpected={unexpected}"
        )
    native_extensions = {
        distribution: _validate_wheel_contents(
            wheel,
            required_native_extension=REQUIRED_NATIVE_EXTENSIONS.get(distribution),
        )
        for distribution, wheel in sorted(wheels_by_distribution.items())
    }
    if sys.platform == "darwin":
        for distribution, wheel in wheels_by_distribution.items():
            _validate_macos_linkage(wheel, native_extensions[distribution])
    manifest = {
        "schema": WHEELHOUSE_SCHEMA,
        "matrix_revision": _revision(root),
        "matrix_version": root_version,
        "component_versions": package_versions,
        "python": sys.version.split()[0],
        "python_abi": sys.implementation.cache_tag or "",
        "source_date_epoch": build_environment["SOURCE_DATE_EPOCH"],
        "build_toolchain": toolchain_versions,
        "operating_system": _normalized_operating_system(platform.system()),
        "architecture": _normalized_architecture(platform.machine()),
        "wheel_count": len(wheels),
        "wheels": [
            {
                "filename": wheel.name,
                "sha256": _sha256(wheel),
                "native_extensions": list(native_extensions[_wheel_distribution(wheel)]),
            }
            for wheel in wheels
        ],
    }
    manifest_path = output / "matrix-wheelhouse-manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
