import json
from pathlib import Path

from tools.release.verify_cutover_rollback import (
    exercise_atomic_config_switch,
    rollback_roots,
)


def _environment(root: str) -> dict[str, object]:
    return {
        "schema": "matrix.environment.v1",
        "matrix_root": "/matrix",
        "projects_root": "/projects",
        "programs": [],
        "remote_machines": [
            {
                "name": "ORACLE",
                "host": "oracle",
                "enabled": True,
                "remote_root": root,
                "qm_root": root,
                "runtime_venv": "~/.venvs/matrix",
                "runtime_config_dir": "~/.config/matrix",
                "requires_vpn": False,
                "engines": [],
                "engine_launchers": {},
                "limits": {
                    "processors": 1,
                    "memory_gb": 1.0,
                    "gpu_count": 0,
                    "neural_engine_count": 0,
                    "max_concurrent_jobs": 1,
                },
            }
        ],
    }


def test_rollback_switch_loads_backup_and_restores_exact_bytes(tmp_path: Path) -> None:
    current = tmp_path / "environment.json"
    backup = tmp_path / "environment.backup.json"
    current.write_text(json.dumps(_environment("~/consolidated"), indent=2) + "\n")
    backup.write_text(json.dumps(_environment("~/original"), indent=2) + "\n")
    original = current.read_bytes()

    roots = rollback_roots(current, backup)
    result = exercise_atomic_config_switch(current, backup)

    assert roots["ORACLE"]["current_root"] == "~/consolidated"
    assert roots["ORACLE"]["rollback_root"] == "~/original"
    assert result["active_configuration_restored"] is True
    assert current.read_bytes() == original
