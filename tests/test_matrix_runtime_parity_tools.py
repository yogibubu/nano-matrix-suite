from __future__ import annotations

import json
from types import SimpleNamespace

from matrix_core import MachineLimits, MatrixEnvironment, RemoteMachine
from tools.audit import check_cross_architecture_parity as artifact_parity
from tools.audit import collect_runtime_parity as runtime_parity


def _environment(tmp_path) -> MatrixEnvironment:
    return MatrixEnvironment(
        matrix_root=str(tmp_path),
        projects_root=str(tmp_path / "projects"),
        programs=(),
        local_limits=MachineLimits(),
        remote_machines=(
            RemoteMachine(
                "compute-a",
                "compute-a.example",
                remote_root="~/matrix-a",
                runtime_venv="~/.venvs/matrix-a",
            ),
            RemoteMachine("disabled", "disabled.example", enabled=False),
        ),
    )


def test_runtime_parity_reads_only_configured_enabled_nodes(tmp_path):
    commands = []
    remote_manifest = {
        "schema": "matrix.runtime-manifest.v1",
        "python": "3.11.0",
        "architecture": "x86_64",
        "operating_system": "Linux",
        "packages": {"matrix-core": "0.1.0rc8"},
        "qualified": True,
        "manifest_sha256": "remote",
    }

    def runner(command, **_kwargs):
        commands.append(command)
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps(remote_manifest, indent=2) + "\n",
            stderr="",
        )

    local_manifest = {
        **remote_manifest,
        "python": "3.13.0",
        "architecture": "arm64",
        "operating_system": "Darwin",
        "manifest_sha256": "local",
    }
    manifests = runtime_parity.collect(
        _environment(tmp_path),
        local_manifest=local_manifest,
        runner=runner,
    )
    result = runtime_parity.report(manifests)

    assert set(manifests) == {"local", "compute-a"}
    assert result["status"] == "PASS"
    assert commands[0][-2] == "compute-a.example"
    assert "matrix-a" in commands[0][-1]


def test_runtime_parity_reports_an_unreachable_node(tmp_path):
    def runner(_command, **_kwargs):
        return SimpleNamespace(returncode=255, stdout="", stderr="not reachable")

    manifests = runtime_parity.collect(_environment(tmp_path), runner=runner)
    result = runtime_parity.report(manifests)

    assert "remote infrastructure unavailable" in manifests["compute-a"]["error"]
    assert "not reachable" in manifests["compute-a"]["error"]
    assert result["status"] == "MISMATCH"
    assert result["comparisons"]["local__compute-a"]["status"] == "UNAVAILABLE"


def test_artifact_parity_uses_environment_nodes(
    tmp_path,
    monkeypatch,
):
    local = {
        "name": "local",
        "host": "local",
        "records": 2,
        "artifact_sha256": "digest",
        "schemas": {"matrix.test.v1": 2},
        "complete_cm5_mayer": 2,
    }
    monkeypatch.setattr(artifact_parity, "local_snapshot", lambda *_args: dict(local))
    commands = []

    def runner(command, **_kwargs):
        commands.append(command)
        payload = {
            key: value
            for key, value in local.items()
            if key not in {"name", "host"}
        }
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps(payload) + "\n",
            stderr="",
        )

    result = artifact_parity.collect(
        _environment(tmp_path),
        tmp_path,
        runner=runner,
    )

    assert result["parity"] is True
    assert result["complete_artifacts"] is True
    assert commands[0][-2] == "compute-a.example"


def test_artifact_parity_rejects_empty_artifact_sets(tmp_path, monkeypatch):
    empty = {
        "name": "local",
        "host": "local",
        "records": 0,
        "artifact_sha256": "empty",
        "schemas": {},
        "complete_cm5_mayer": 0,
    }
    monkeypatch.setattr(artifact_parity, "local_snapshot", lambda *_args: dict(empty))

    def runner(_command, **_kwargs):
        payload = {key: value for key, value in empty.items() if key not in {"name", "host"}}
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps(payload) + "\n",
            stderr="",
        )

    result = artifact_parity.collect(
        _environment(tmp_path),
        tmp_path,
        runner=runner,
    )

    assert result["artifact_parity"] is False
    assert result["parity"] is False
