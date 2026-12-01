from __future__ import annotations

from dataclasses import replace
import os
import subprocess
import sys

from matrix_core import RemoteMachine, default_environment, write_environment


def test_remote_qm_smoke_tool_is_dry_run_by_default(tmp_path):
    source = tmp_path / "h2.gjf"
    source.write_text("%chk=h2\n#p HF/STO-3G\n\nH2\n\n0 1\nH 0 0 -0.35\nH 0 0 0.35\n", encoding="utf-8")
    environment = default_environment(
        matrix_root=tmp_path / "MATRIX",
        projects_root=tmp_path / "projects",
    )
    environment = replace(
        environment,
        remote_machines=(
            RemoteMachine(
                "MAC-STUDIO",
                "mac-studio.example.invalid",
                engines=("gdv",),
            ),
        ),
    )
    environment_path = write_environment(environment, tmp_path / "environment.json")
    result = subprocess.run(
        [
            sys.executable,
            "tools/campaigns/remote_qm_smoke.py",
            str(source),
            "--machine",
            "MAC-STUDIO",
        ],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "MATRIX_CONFIG": str(environment_path)},
    )
    assert "DRY-RUN" in result.stdout
    assert "MAC-STUDIO" in result.stdout
    assert "mac-studio.example.invalid" in result.stdout
