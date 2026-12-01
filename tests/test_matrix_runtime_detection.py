from __future__ import annotations

import json

from matrix_core import (
    ExternalProgram,
    MachineLimits,
    MatrixEnvironment,
    RUNTIME_MACHINE_SCHEMA,
    detect_external_programs,
    detect_runtime_machine,
    environment_exports,
    normalize_architecture,
    normalize_operating_system,
    refresh_runtime_environment,
    runtime_machine_schema_path,
)


def _limits(
    *,
    processors: int = 8,
    memory_gb: float = 32.0,
    gpu_count: int = 0,
    neural_engine_count: int = 0,
    max_concurrent_jobs: int = 4,
) -> MachineLimits:
    return MachineLimits(
        processors=processors,
        memory_gb=memory_gb,
        gpu_count=gpu_count,
        neural_engine_count=neural_engine_count,
        max_concurrent_jobs=max_concurrent_jobs,
    )


def test_runtime_machine_normalizes_supported_platform_facts():
    cases = (
        ("Darwin", "aarch64", "macos", "arm64"),
        ("macOS", "AMD64", "macos", "x86_64"),
        ("Linux", "x64", "linux", "x86_64"),
    )

    for operating_system, architecture, expected_system, expected_architecture in cases:
        machine = detect_runtime_machine(
            node_name="portable-node",
            hostname="portable.example",
            operating_system=operating_system,
            operating_system_release="test-release",
            architecture=architecture,
            processor="test-processor",
            limits=_limits(),
        )

        assert machine.schema == RUNTIME_MACHINE_SCHEMA
        assert machine.operating_system == expected_system
        assert machine.architecture == expected_architecture
        assert machine.node_name == "portable-node"
        assert machine.hostname == "portable.example"

    assert normalize_operating_system("Darwin") == "macos"
    assert normalize_architecture("aarch64") == "arm64"


def test_runtime_machine_payload_matches_bundled_schema():
    machine = detect_runtime_machine(
        node_name="MAC-STUDIO",
        hostname="mac-studio.example.invalid",
        operating_system="Darwin",
        operating_system_release="25.0",
        architecture="arm64",
        processor="Apple Silicon",
        limits=_limits(gpu_count=1, neural_engine_count=1),
    )
    schema = json.loads(runtime_machine_schema_path().read_text(encoding="utf-8"))

    assert runtime_machine_schema_path().is_file()
    assert schema["properties"]["schema"]["const"] == RUNTIME_MACHINE_SCHEMA
    try:
        import jsonschema
    except ModuleNotFoundError:
        jsonschema = None
    if jsonschema is not None:
        jsonschema.validate(machine.to_dict(), schema)


def test_external_program_environment_override_is_canonical(tmp_path, monkeypatch):
    executable = tmp_path / "custom-orca"
    executable.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    executable.chmod(0o755)
    monkeypatch.setenv("MATRIX_ORCA_EXE", str(executable))

    programs = {item.key: item for item in detect_external_programs()}

    assert programs["orca"].enabled
    assert programs["orca"].executable == str(executable.resolve())


def test_nwchem_environment_override_is_discovered_for_keymaker(tmp_path, monkeypatch):
    executable = tmp_path / "nwchem"
    executable.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    executable.chmod(0o755)
    monkeypatch.setenv("MATRIX_NWCHEM_EXE", str(executable))

    programs = {item.key: item for item in detect_external_programs()}

    assert programs["nwchem"].enabled
    assert programs["nwchem"].executable == str(executable.resolve())


def test_runtime_refresh_preserves_policy_and_replaces_machine_facts(tmp_path):
    current_orca = tmp_path / "orca"
    current_orca.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    current_orca.chmod(0o755)
    stored = MatrixEnvironment(
        matrix_root=str(tmp_path / "MATRIX"),
        projects_root=str(tmp_path / "projects"),
        programs=(
            ExternalProgram("orca", "ORCA", "qm", "/old-machine/orca", True),
            ExternalProgram("xtb", "xTB", "qm", "/old-machine/xtb", False),
        ),
        local_limits=_limits(processors=2, memory_gb=4.0, max_concurrent_jobs=3),
    )
    machine = detect_runtime_machine(
        node_name="ORACLE",
        hostname="oracle.example",
        operating_system="Linux",
        architecture="AMD64",
        limits=_limits(
            processors=64,
            memory_gb=256.0,
            gpu_count=4,
            max_concurrent_jobs=12,
        ),
    )
    refreshed = refresh_runtime_environment(
        stored,
        machine=machine,
        detected_programs=(
            ExternalProgram("orca", "ORCA", "qm", str(current_orca), True),
            ExternalProgram("xtb", "xTB", "qm", str(current_orca), True),
        ),
    )

    assert refreshed.program("orca") == ExternalProgram(
        "orca", "ORCA", "qm", str(current_orca), True
    )
    assert refreshed.program("xtb") == ExternalProgram(
        "xtb", "xTB", "qm", str(current_orca), False
    )
    assert refreshed.local_limits.processors == 64
    assert refreshed.local_limits.memory_gb == 256.0
    assert refreshed.local_limits.gpu_count == 4
    assert refreshed.local_limits.max_concurrent_jobs == 3


def test_environment_exports_include_normalized_runtime_identity(tmp_path, monkeypatch):
    monkeypatch.setenv("MATRIX_NODE_NAME", "portable-node")
    environment = MatrixEnvironment(
        matrix_root=str(tmp_path / "MATRIX"),
        projects_root=str(tmp_path / "projects"),
        programs=(),
        local_limits=_limits(),
    )

    exports = environment_exports(environment, config_path=tmp_path / "environment.json")

    assert exports["MATRIX_NODE_NAME"] == "portable-node"
    assert exports["MATRIX_OPERATING_SYSTEM"] in {"macos", "linux"}
    assert exports["MATRIX_ARCHITECTURE"] in {"arm64", "x86_64"}
