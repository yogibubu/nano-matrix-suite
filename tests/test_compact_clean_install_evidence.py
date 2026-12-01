import json
from pathlib import Path

from tools.release.compact_clean_install_evidence import compact


def test_compact_replaces_disposable_environment_with_hashes(tmp_path: Path) -> None:
    output = tmp_path / "clean-install"
    native = output / "venv/lib/python/site-packages/matrix_link/_optimizer_native.so"
    native.parent.mkdir(parents=True)
    native.write_bytes(b"native-extension")
    qualification = {
        "status": "PASS",
        "native_modules": {"matrix_link._optimizer_native": str(native)},
    }
    (output / "qualification.json").write_text(json.dumps(qualification), encoding="utf-8")

    result = compact(output)

    assert result["environment_removed_after_validation"] is True
    assert not (output / "venv").exists()
    record = result["native_modules"]["matrix_link._optimizer_native"]
    assert record["relative_path"].endswith("matrix_link/_optimizer_native.so")
    assert len(record["sha256"]) == 64
