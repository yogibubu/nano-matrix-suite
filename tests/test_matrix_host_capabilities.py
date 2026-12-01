from __future__ import annotations

from datetime import datetime, timezone
import json

from matrix_core import (
    ExternalProgram,
    HOST_CAPABILITY_SNAPSHOT_SCHEMA,
    HostCapabilitySnapshot,
    MachineLimits,
    MatrixEnvironment,
    RemoteMachine,
    build_host_capability_snapshot,
    host_capability_snapshot_schema_path,
    normalize_architecture,
    normalize_operating_system,
    package_capabilities,
    probe_remote_host_capabilities,
    qualify_environment_hosts,
    qualify_host_snapshot,
    unreachable_host_capability_snapshot,
)
from matrix_gui.app import run as run_matrix_gui
from matrix_gui.keymaker_cli import run as run_matrix_keymaker


class _Completed:
    def __init__(self, stdout: str, returncode: int = 0) -> None:
        self.stdout = stdout
        self.stderr = ""
        self.returncode = returncode


def _environment(tmp_path, *, executable: str = "") -> MatrixEnvironment:
    return MatrixEnvironment(
        matrix_root=str(tmp_path),
        projects_root=str(tmp_path / "projects"),
        programs=(
            ExternalProgram(
                "et",
                "eT",
                "qm",
                executable=executable,
                enabled=bool(executable),
            ),
        ),
        local_limits=MachineLimits(
            processors=12,
            memory_gb=64.0,
            gpu_count=1,
            max_concurrent_jobs=3,
        ),
    )


def test_local_snapshot_records_packages_programs_commit_and_architecture(tmp_path):
    executable = tmp_path / "eT"
    executable.write_text("#!/bin/sh\n", encoding="utf-8")

    def runner(command, **_kwargs):
        return _Completed("abc123\n" if "rev-parse" in command else "")

    snapshot = build_host_capability_snapshot(
        _environment(tmp_path, executable=str(executable)),
        runner=runner,
        observed_at_utc="2026-08-02T12:00:00+00:00",
    )

    assert snapshot.schema == HOST_CAPABILITY_SNAPSHOT_SCHEMA
    assert snapshot.matrix_commit == "abc123"
    assert snapshot.dirty_files == 0
    assert set(snapshot.packages) == {record.package for record in package_capabilities()}
    assert "matrix-et" in snapshot.packages
    assert "et" in snapshot.programs
    assert "QM_PROVIDER_ET" in snapshot.capabilities
    assert snapshot.limits.max_concurrent_jobs == 3
    assert normalize_operating_system("Darwin") == "macos"
    assert normalize_architecture("aarch64") == "arm64"


def test_host_snapshot_round_trip_and_bundled_schema(tmp_path):
    snapshot = HostCapabilitySnapshot(
        name="ORACLE",
        kind="remote",
        host="oracle",
        observed_at_utc="2026-08-02T12:00:00+00:00",
        reachable=True,
        operating_system="linux",
        architecture="x86_64",
        python_version="3.13.5",
        python_abi="cpython-313-x86_64-linux-gnu",
        matrix_commit="abc123",
        dirty_files=0,
        packages=("matrix-core",),
        capabilities=("WORKSPACE_MANAGEMENT",),
        programs=("cfour",),
        native_backends=(),
        limits=MachineLimits(processors=32, memory_gb=128.0),
        package_count=len(package_capabilities()),
    )
    payload = snapshot.to_dict()
    restored = HostCapabilitySnapshot.from_dict(payload)
    schema = json.loads(host_capability_snapshot_schema_path().read_text(encoding="utf-8"))

    assert restored == snapshot
    assert schema["$id"] == HOST_CAPABILITY_SNAPSHOT_SCHEMA
    try:
        import jsonschema
    except ModuleNotFoundError:
        jsonschema = None
    if jsonschema is not None:
        jsonschema.validate(payload, schema)


def test_qualification_requires_matching_fresh_clean_capabilities():
    snapshot = HostCapabilitySnapshot(
        name="MAC-STUDIO",
        kind="remote",
        host="mac-studio",
        observed_at_utc="2026-08-02T12:00:00+00:00",
        reachable=True,
        operating_system="macos",
        architecture="arm64",
        python_version="3.13.5",
        python_abi="cpython-313-darwin",
        matrix_commit="abc123",
        dirty_files=0,
        packages=("matrix-core", "matrix-gaussian"),
        capabilities=("QM_PROVIDER_GAUSSIAN",),
        programs=("g16",),
        native_backends=("matrix_chem._chem_native",),
        limits=MachineLimits(
            processors=12,
            memory_gb=64.0,
            gpu_count=1,
            neural_engine_count=1,
        ),
        package_count=len(package_capabilities()),
    )

    accepted = qualify_host_snapshot(
        snapshot,
        expected_commit="abc123",
        expected_python_abi="cpython-313-darwin",
        expected_operating_system="darwin",
        expected_architecture="aarch64",
        required_packages=("matrix-gaussian",),
        required_capabilities=("QM_PROVIDER_GAUSSIAN",),
        required_programs=("g16",),
        required_native_backends=("matrix_chem._chem_native",),
        required_systems=("macos",),
        required_architectures=("arm64",),
        cpu_cores=8,
        memory_gb=32.0,
        gpu_count=1,
        neural_engine_count=1,
        now=datetime(2026, 8, 2, 12, 5, tzinfo=timezone.utc),
    )
    rejected = qualify_host_snapshot(
        snapshot,
        expected_commit="different",
        expected_python_abi="cpython-312-darwin",
        expected_operating_system="linux",
        expected_architecture="x86_64",
        required_capabilities=("QM_PROVIDER_ET",),
        required_native_backends=("matrix_zaff._zaff_native",),
        memory_gb=128.0,
        gpu_count=2,
        neural_engine_count=2,
        now=datetime(2026, 8, 2, 13, 0, tzinfo=timezone.utc),
    )

    assert accepted.eligible
    assert accepted.issues == ()
    assert not rejected.eligible
    assert any("expected different" in issue for issue in rejected.issues)
    assert any("Python ABI" in issue for issue in rejected.issues)
    assert any("operating system" in issue for issue in rejected.issues)
    assert any("architecture" in issue for issue in rejected.issues)
    assert any("missing capabilities" in issue for issue in rejected.issues)
    assert any("snapshot is stale" in issue for issue in rejected.issues)
    assert any("128 GB" in issue for issue in rejected.issues)
    assert any("missing native backends" in issue for issue in rejected.issues)
    assert any("2 GPU" in issue for issue in rejected.issues)


def test_unreachable_snapshot_is_never_qualified():
    snapshot = unreachable_host_capability_snapshot(
        name="ORACLE",
        host="oracle",
        error="SSH timeout",
        observed_at_utc="2026-08-02T12:00:00+00:00",
    )
    result = qualify_host_snapshot(
        snapshot,
        now=datetime(2026, 8, 2, 12, 1, tzinfo=timezone.utc),
    )

    assert not snapshot.reachable
    assert not result.eligible
    assert "SSH timeout" in result.issues


def test_remote_probe_uses_only_the_configured_machine_contract():
    machine = RemoteMachine(
        "compute-node",
        "compute.example",
        remote_root="~/matrix-source",
        runtime_venv="~/.venvs/matrix-runtime",
        runtime_config_dir="~/.config/matrix-runtime",
    )
    snapshot = HostCapabilitySnapshot(
        name=machine.name,
        kind="remote",
        host=machine.host,
        observed_at_utc="2026-08-02T12:00:00+00:00",
        reachable=True,
        operating_system="linux",
        architecture="x86_64",
        python_version="3.11.0",
        python_abi="cpython-311",
        matrix_commit="abc123",
        dirty_files=0,
        packages=("matrix-core",),
        capabilities=("WORKSPACE_MANAGEMENT",),
        programs=(),
        native_backends=(),
        limits=MachineLimits(processors=32, memory_gb=128.0),
    )
    commands = []

    def runner(command, **_kwargs):
        commands.append(command)
        return _Completed(json.dumps(snapshot.to_dict()))

    observed = probe_remote_host_capabilities(machine, runner=runner)

    assert observed == snapshot
    assert commands[0][-2] == machine.host
    assert "matrix-source" in commands[0][-1]
    assert "matrix-runtime" in commands[0][-1]
    assert "matrix-runtime-set" not in commands[0][-1]


def test_environment_qualification_compares_every_node_to_local_commit(tmp_path):
    environment = MatrixEnvironment(
        matrix_root=str(tmp_path),
        projects_root=str(tmp_path / "projects"),
        programs=(),
        local_limits=MachineLimits(processors=4, memory_gb=16.0),
        remote_machines=(
            RemoteMachine(
                "compute-node",
                "compute.example",
                expected_operating_system="linux",
                expected_architecture="x86_64",
                expected_python_abi="cpython-311",
            ),
        ),
    )

    def local_runner(command, **_kwargs):
        return _Completed("abc123\n" if "rev-parse" in command else "")

    remote = HostCapabilitySnapshot(
        name="compute-node",
        kind="remote",
        host="compute.example",
        observed_at_utc=datetime.now(timezone.utc).isoformat(),
        reachable=True,
        operating_system="linux",
        architecture="x86_64",
        python_version="3.11.0",
        python_abi="cpython-311",
        matrix_commit="abc123",
        dirty_files=0,
        packages=("matrix-core",),
        capabilities=("WORKSPACE_MANAGEMENT",),
        programs=(),
        native_backends=(),
        limits=MachineLimits(),
        package_count=len(package_capabilities()),
    )

    def remote_runner(_command, **_kwargs):
        return _Completed(json.dumps(remote.to_dict()))

    report = qualify_environment_hosts(
        environment,
        local_runner=local_runner,
        remote_runner=remote_runner,
    )

    assert report["status"] == "PASS"
    assert [node["name"] for node in report["nodes"]] == ["local", "compute-node"]


def test_keymaker_cli_surfaces_print_the_local_snapshot(capsys):
    assert run_matrix_gui(["--host-snapshot-json"]) == 0
    gui_payload = json.loads(capsys.readouterr().out)
    assert gui_payload["schema"] == HOST_CAPABILITY_SNAPSHOT_SCHEMA
    assert gui_payload["kind"] == "local"

    assert run_matrix_keymaker(["--host-snapshot-json"]) == 0
    cli_payload = json.loads(capsys.readouterr().out)
    assert cli_payload["schema"] == HOST_CAPABILITY_SNAPSHOT_SCHEMA
    assert "matrix-core" in cli_payload["packages"]
