from __future__ import annotations

from pathlib import Path

from tools.audit.compare_host_capability_snapshots import compare


def test_compare_host_capability_snapshots_reports_hardware_differences(tmp_path: Path) -> None:
    first = tmp_path / "oracle.json"
    second = tmp_path / "mac.json"
    first.write_text(
        '{"name":"ORACLE","matrix_commit":"abc","package_count":36,"limits":{"gpu_count":0,"neural_engine_count":0}}',
        encoding="utf-8",
    )
    second.write_text(
        '{"name":"MAC","matrix_commit":"abc","package_count":36,"limits":{"gpu_count":1,"neural_engine_count":1}}',
        encoding="utf-8",
    )
    report = compare([first, second])
    assert report["same_commit"] is True
    assert report["hosts"][0]["gpu_count"] == 0
    assert report["hosts"][1]["neural_engine_count"] == 1
