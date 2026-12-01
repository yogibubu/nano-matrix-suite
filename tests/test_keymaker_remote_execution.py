from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

from matrix_gui.keymaker_remote_execution import (
    REMOTE_KEYMAKER_EXECUTION_SCHEMA,
    RemoteKeymakerError,
    remote_keymaker_monitor_command,
    run_remote_keymaker_job,
)


class _Completed:
    def __init__(self, stdout: str = "", stderr: str = "", returncode: int = 0) -> None:
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = returncode


def test_remote_keymaker_stages_runs_and_localizes_the_result(tmp_path, monkeypatch):
    source = tmp_path / "geometry.xyz"
    source.write_text("1\nH\nH 0 0 0\n", encoding="utf-8")
    expected = tmp_path / "result.json"
    request = tmp_path / "request.json"
    request.write_text(
        json.dumps(
            {
                "schema": "matrix.keymaker.menu_request.v1",
                "inputs": [{"role": "geometry", "path": str(source)}],
                "options": {},
                "expected_result": str(expected),
            }
        ),
        encoding="utf-8",
    )
    authorization = tmp_path / "calculation-authorization-bundle.json"
    authorization.write_text('{"authorized": true}\n', encoding="utf-8")
    monkeypatch.setenv("MATRIX_CALCULATION_AUTHORIZATION_BUNDLE", str(authorization))
    monkeypatch.setattr(
        "matrix_gui.keymaker_remote_execution.write_delegated_calculation_authorization_bundle",
        lambda path, _parent, **_kwargs: Path(path).write_text(
            '{"delegated": true}\n', encoding="utf-8"
        ),
    )
    target = {
        "name": "ORACLE",
        "kind": "remote",
        "host": "oracle",
        "remote_root": "~/MATRIX",
        "runtime_venv": "~/.venvs/matrix",
        "runtime_config_dir": "~/.config/matrix",
        "qualified": True,
    }
    observed = []

    def runner(command, **_kwargs):
        observed.append(tuple(command))
        if command[0] == "ssh" and "nohup bash" in command[-1]:
            return _Completed("4242\n")
        if command[0] == "ssh" and command[-1].startswith("python3 -c"):
            return _Completed("/remote/MATRIX\n")
        if command[0] == "ssh" and "if test -f" in command[-1]:
            return _Completed("FINISHED 0\n")
        if command[0] == "scp" and "-r" in command:
            remote_source = next(value for value in command if value.startswith("oracle:"))
            remote_job = remote_source.removeprefix("oracle:").removesuffix("/.")
            destination = Path(command[-1])
            (destination / "outputs").mkdir(parents=True, exist_ok=True)
            artifact = destination / "outputs" / "value.json"
            artifact.write_text('{"energy": -1.0}\n', encoding="utf-8")
            (destination / "result.json").write_text(
                json.dumps({"artifact": f"{remote_job}/outputs/value.json"}),
                encoding="utf-8",
            )
            return _Completed()
        return _Completed()

    result = run_remote_keymaker_job(
        request,
        (sys.executable, "-m", "matrix_gui.keymaker_tool_runner"),
        target=target,
        poll_seconds=0.01,
        runner=runner,
        sleeper=lambda _seconds: None,
        persistent_identity=False,  # Retain coverage of the legacy transport path.
    )

    payload = json.loads(expected.read_text(encoding="utf-8"))
    assert result.schema == REMOTE_KEYMAKER_EXECUTION_SCHEMA
    assert result.target == "ORACLE"
    assert result.exit_code == 0
    assert Path(payload["artifact"]).is_file()
    assert (
        json.loads((tmp_path / "remote-keymaker.json").read_text(encoding="utf-8"))["status"]
        == "complete"
    )
    assert any(command[0] == "scp" and str(source) in command for command in observed)
    submitted = next(command for command in observed if "nohup bash" in command[-1])
    assert "matrix-runtime-set" in submitted[-1]
    assert "export MATRIX_HOME" in submitted[-1]
    assert 'export MATRIX_VENV="$runtime_venv"' in submitted[-1]
    assert "export PYTHONPATH" in submitted[-1]
    assert '"$runtime_venv/bin/python"' in submitted[-1]
    assert "export MATRIX_CALCULATION_AUTHORIZATION_BUNDLE=" in submitted[-1]
    assert any(
        command[0] == "scp"
        and any(
            "remote-calculation-authorization-bundle.json" in part
            for part in command
        )
        for command in observed
    )
    assert "MATRIX_KEYMAKER_REQUEST" in submitted[-1]
    staged = json.loads(
        (tmp_path / "remote-keymaker-request.json").read_text(encoding="utf-8")
    )
    assert staged["execution_target"]["kind"] == "local"
    assert staged["execution_target"]["execution_node"]["name"] == "ORACLE"


def test_remote_monitor_command_serializes_target_and_owner_command(tmp_path):
    request = tmp_path / "request.json"
    target = {
        "name": "MAC-STUDIO",
        "kind": "remote",
        "host": "mac-studio",
        "qualified": True,
    }

    command = remote_keymaker_monitor_command(
        request,
        ("matrix", "gaussian", "promote-fchk"),
        target=target,
    )

    assert command[1:3] == ("-m", "matrix_gui.keymaker_remote_execution")
    assert json.loads(command[command.index("--target-json") + 1])["name"] == "MAC-STUDIO"
    assert command.index("--target-json") < command.index(str(request.resolve()))
    assert command[-3:] == ("matrix", "gaussian", "promote-fchk")


def test_remote_monitor_failure_persists_a_recoverable_checkpoint(tmp_path):
    request = tmp_path / "request.json"
    request.write_text(
        json.dumps({"expected_result": str(tmp_path / "result.json")}),
        encoding="utf-8",
    )
    target = {
        "name": "ORACLE",
        "host": "oracle",
        "remote_root": "~/MATRIX",
        "qualified": True,
    }

    def runner(command, **_kwargs):
        if command[0] == "ssh" and command[-1].startswith("python3 -c"):
            return _Completed("/remote/MATRIX\n")
        if command[0] == "ssh" and "nohup bash" in command[-1]:
            return _Completed("4242\n")
        if command[0] == "ssh" and "if test -f" in command[-1]:
            return _Completed(stderr="connection reset", returncode=255)
        return _Completed()

    with pytest.raises(RemoteKeymakerError, match="monitor remote Keymaker job"):
        run_remote_keymaker_job(
            request,
            ("owner-tool",),
            target=target,
            poll_seconds=0.01,
            runner=runner,
            sleeper=lambda _seconds: None,
            persistent_identity=False,  # Legacy metadata remains inspectable explicitly.
        )

    metadata = json.loads((tmp_path / "remote-keymaker.json").read_text(encoding="utf-8"))
    assert metadata["status"] == "interrupted"
    assert metadata["recoverable"] is True
    assert metadata["pid"] == "4242"
