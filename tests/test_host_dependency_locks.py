from hashlib import sha256
import json
from pathlib import Path

from tools.release.generate_host_constraints import (
    HOST_LOCK_MANIFEST_SCHEMA,
    render_lock,
    write_locks,
)


def _snapshot(name: str, system: str, architecture: str, python: str) -> dict[str, object]:
    return {
        "name": name,
        "host": name.casefold(),
        "operating_system": system,
        "architecture": architecture,
        "python": python,
        "packages": {"NumPy": "2.3.3", "matrix_core": "0.1.0rc8"},
    }


def test_host_lock_is_exact_normalized_and_pip_compatible() -> None:
    rendered = render_lock(_snapshot("ORACLE", "Linux", "x86_64", "3.11.13"))
    assert "numpy==2.3.3" in rendered
    assert "matrix-core==0.1.0rc8" not in rendered
    assert "python==" not in rendered


def test_host_lock_manifest_binds_each_file_by_sha256(tmp_path: Path) -> None:
    payload = write_locks(
        [
            _snapshot("ORACLE", "Linux", "x86_64", "3.11.13"),
            _snapshot("MAC-STUDIO", "Darwin", "arm64", "3.12.13"),
        ],
        tmp_path,
        source_tag="release-v1",
    )

    assert payload["schema"] == HOST_LOCK_MANIFEST_SCHEMA
    for record in payload["hosts"].values():
        path = tmp_path / record["filename"]
        assert sha256(path.read_bytes()).hexdigest() == record["sha256"]
    assert json.loads((tmp_path / "host-lock-manifest.json").read_text()) == payload
