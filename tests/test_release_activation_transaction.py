from pathlib import Path

import pytest

from tools.release import activate_qualified_release as activation


def test_partial_activation_rolls_back_completed_switches(monkeypatch, tmp_path: Path) -> None:
    machines = [
        {"name": "ORACLE", "host": "oracle", "remote_root": "/source"},
        {"name": "MAC-STUDIO", "host": "mac", "remote_root": "/source"},
    ]
    rolled_back = []

    monkeypatch.setattr(
        activation,
        "_prepare_host",
        lambda machine, tag, commit: {
            "target": f"/{machine['name']}/v7",
            "previous": f"/{machine['name']}/v6",
        },
    )

    def switch(machine, *, target, expected_previous):
        if machine["name"] == "MAC-STUDIO":
            raise RuntimeError("offline")
        return {"current": target, "previous": expected_previous}

    monkeypatch.setattr(activation, "_switch_host", switch)
    monkeypatch.setattr(
        activation,
        "_rollback_host",
        lambda machine, *, activated, previous: rolled_back.append(
            (machine["name"], activated, previous)
        ),
    )
    monkeypatch.setattr(
        activation,
        "_update_environment",
        lambda path: pytest.fail("environment must not change after a partial switch"),
    )

    with pytest.raises(RuntimeError, match="all completed switches rolled back"):
        activation.activate_hosts(
            machines,
            tag="release-v7",
            commit="a" * 40,
            environment_path=tmp_path / "environment.json",
        )

    assert rolled_back == [("ORACLE", "/ORACLE/v7", "/ORACLE/v6")]


def test_post_activation_smoke_uses_current_release_and_checks_import_origins() -> None:
    machine = {
        "name": "ORACLE",
        "host": "oracle",
        "runtime_venv": "~/.venvs/matrix",
    }

    script = activation._post_activation_script(
        machine,
        tag="release-v7",
        commit="a" * 40,
    )

    assert '"$HOME/nano-MATRIX-current"' in script
    assert "escaped active release" in script
    assert "run_golden_matrix_workflow.py" in script
    assert "MATRIX_SMOKE_INSTALLED_RUNTIME=1" in script


def test_post_activation_failure_rolls_back_every_switched_host(
    monkeypatch, tmp_path: Path
) -> None:
    machines = [
        {"name": "ORACLE", "host": "oracle", "remote_root": "/source"},
        {"name": "MAC-STUDIO", "host": "mac", "remote_root": "/source"},
    ]
    rolled_back = []
    monkeypatch.setattr(
        activation,
        "_prepare_host",
        lambda machine, tag, commit: {
            "target": f"/{machine['name']}/v7",
            "previous": f"/{machine['name']}/v6",
        },
    )
    monkeypatch.setattr(
        activation,
        "_switch_host",
        lambda machine, *, target, expected_previous: {
            "current": target,
            "previous": expected_previous,
        },
    )

    def verify(machine, *, tag, commit):
        if machine["name"] == "MAC-STUDIO":
            raise RuntimeError("smoke failed")
        return {"workflow_passed": True}

    monkeypatch.setattr(activation, "_verify_host", verify)
    monkeypatch.setattr(
        activation,
        "_rollback_host",
        lambda machine, *, activated, previous: rolled_back.append(machine["name"]),
    )
    monkeypatch.setattr(
        activation,
        "_update_environment",
        lambda path: pytest.fail("environment must not change after smoke failure"),
    )

    with pytest.raises(RuntimeError, match="all completed switches rolled back"):
        activation.activate_hosts(
            machines,
            tag="release-v7",
            commit="a" * 40,
            environment_path=tmp_path / "environment.json",
        )

    assert rolled_back == ["MAC-STUDIO", "ORACLE"]
