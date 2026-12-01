from pathlib import Path
from hashlib import sha256
import json
import platform
import sys

from matrix_core.host_capabilities import normalize_architecture
from matrix_core.manifest import build_run_manifest
from tools.audit.check_runtime_parity import compare


ROOT = Path(__file__).resolve().parents[1]


def test_runtime_policy_and_bootstrap_are_present() -> None:
    policy = (ROOT / "config/python/PYTHON_POLICY.md").read_text(encoding="utf-8")
    lock = (ROOT / "config/python/matrix-arm64-py312.lock").read_text(encoding="utf-8")
    linux_lock = (ROOT / "config/python/matrix-linux-x86_64-py311.lock").read_text(
        encoding="utf-8"
    )
    manifest = json.loads(
        (ROOT / "config/python/host-lock-manifest.json").read_text(encoding="utf-8")
    )
    assert "Python 3.12" in policy
    assert "python=3.12" in lock
    assert "python=3.11" in linux_lock
    for record in manifest["hosts"].values():
        path = ROOT / "config/python" / record["filename"]
        assert sha256(path.read_bytes()).hexdigest() == record["sha256"]
    assert (ROOT / "tools/maintenance/bootstrap_matrix_python.sh").stat().st_mode & 0o111


def test_architecture_aliases_are_portable() -> None:
    assert normalize_architecture("aarch64") == "arm64"
    assert normalize_architecture("amd64") == "x86_64"
    assert platform.machine()
    assert sys.version_info >= (3, 11)


def test_run_manifest_records_python_runtime(tmp_path: Path) -> None:
    payload = build_run_manifest(workflow="runtime", status="PASS", run_dir=tmp_path).to_dict()
    assert payload["python_version"]
    assert payload["python_executable"]
    assert payload["python_abi"]
    assert payload["architecture"]
    assert payload["environment_prefix"]


def test_runtime_parity_reports_mismatched_packages() -> None:
    result = compare({"packages": {"matrix-seraph": "1"}}, {"packages": {"matrix-seraph": "2"}})
    assert result["status"] == "MISMATCH"
    assert "matrix-seraph" in result["package_mismatches"]


def test_runtime_parity_accepts_identical_unqualified_manifests() -> None:
    manifest = {"packages": {"matrix-seraph": "1"}, "qualified": False}

    result = compare(manifest, manifest)

    assert result["status"] == "PASS"
    assert result["qualified"] == {"left": False, "right": False}


def test_runtime_parity_reports_qualification_mismatch() -> None:
    left = {"packages": {"matrix-seraph": "1"}, "qualified": True}
    right = {"packages": {"matrix-seraph": "1"}, "qualified": False}

    result = compare(left, right)

    assert result["status"] == "MISMATCH"
