from __future__ import annotations

import hashlib
import os
import time

import pytest

from matrix_core import (
    commit_validated_handoff,
    promote_verified_download,
    rsync_download_command,
    validate_tool_compatibility,
)
from matrix_gui.owner_engines.keymaker_pipeline import KeymakerPipeline
from matrix_gui.keymaker_production_control import RemoteTransferManager


def test_tool_compatibility_checks_schema_capability_and_version(tmp_path):
    compatible = validate_tool_compatibility(
        {
            "tool": "ORACLE",
            "version": "2.4.0",
            "output_schemas": ["matrix.geometry.v2"],
            "capabilities": ["atom-order"],
        },
        {
            "tool": "LINK",
            "version": "1.8.0",
            "input_schemas": ["matrix.geometry.v2"],
            "capabilities": ["atom-order"],
            "minimum_producer_version": "2.3",
        },
        handoff_schema="matrix.geometry.v2",
        required_capabilities=["atom-order"],
    )
    incompatible = validate_tool_compatibility(
        {
            "tool": "ORACLE",
            "version": "2.2.9",
            "output_schemas": ["matrix.geometry.v1"],
            "capabilities": [],
        },
        {
            "tool": "LINK",
            "input_schemas": ["matrix.geometry.v2"],
            "capabilities": ["atom-order"],
            "minimum_producer_version": "2.3",
        },
        handoff_schema="matrix.geometry.v2",
        required_capabilities=["atom-order"],
    )

    assert compatible["compatible"] is True
    assert incompatible["compatible"] is False
    assert len(incompatible["issues"]) >= 3

    xyz = tmp_path / "system.xyz"
    xyz.write_text("1\nsystem\nH 0 0 0\n", encoding="utf-8")
    pipeline = KeymakerPipeline(tmp_path / "session")
    pipeline.prepare_input(
        source_type="XYZ",
        source=str(xyz),
        molecule_count=1,
        open_in_avogadro=False,
    )
    prepared = pipeline.prepare_menu_request(
        "exploitation",
        options={
            "handoff_schema": "matrix.geometry.v2",
            "producer_contract": {
                "tool": "old producer",
                "output_schemas": ["matrix.geometry.v1"],
            },
            "consumer_contract": {
                "tool": "LINK",
                "input_schemas": ["matrix.geometry.v2"],
            },
        },
    )
    assert (
        prepared["operations"]["compatibility_handshakes"]["exploitation"][
            "compatible"
        ]
        is False
    )
    with pytest.raises(ValueError, match="compatibility check failed"):
        pipeline.launch_menu_background(
            "exploitation", command=("owner-tool",)
        )


def test_atomic_handoff_receipt_is_written_only_after_full_validation(tmp_path):
    result = tmp_path / "result.json"
    artifact = tmp_path / "minimum.xyz"
    receipt = tmp_path / "handoff-receipt.json"
    result.write_text('{"status":"complete"}\n', encoding="utf-8")
    artifact.write_text("1\nminimum\nH 0 0 0\n", encoding="utf-8")

    with pytest.raises(ValueError, match="checksum mismatch"):
        commit_validated_handoff(
            receipt,
            result_path=result,
            artifacts=[
                {
                    "role": "validated_minimum",
                    "path": str(artifact),
                    "sha256": "0" * 64,
                }
            ],
            producer="LINK",
            consumer="Properties",
        )
    assert not receipt.exists()

    committed = commit_validated_handoff(
        receipt,
        result_path=result,
        artifacts=[{"role": "validated_minimum", "path": str(artifact)}],
        producer="LINK",
        consumer="Properties",
    )

    assert receipt.is_file()
    assert committed["status"] == "committed"
    assert committed["artifacts"][0]["sha256"] == hashlib.sha256(
        artifact.read_bytes()
    ).hexdigest()


def test_remote_transfer_is_resumable_background_and_checksum_gated(
    tmp_path, monkeypatch
):
    command = rsync_download_command(
        host="researcher@oracle.example.invalid",
        remote_path="/data/result.bin",
        partial_path=tmp_path / "result.bin.partial",
    )
    assert command[1:4] == ("--partial", "--append-verify", "--protect-args")

    partial = tmp_path / "manual.partial"
    destination = tmp_path / "manual.bin"
    partial.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="checksum mismatch"):
        promote_verified_download(
            partial,
            destination,
            expected_sha256=hashlib.sha256(b"expected").hexdigest(),
        )
    assert partial.is_file()
    assert not destination.exists()

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_rsync = bin_dir / "rsync"
    fake_rsync.write_text(
        "#!/bin/sh\n"
        "for last do :; done\n"
        "printf verified-transfer > \"$last\"\n",
        encoding="utf-8",
    )
    fake_rsync.chmod(0o755)
    monkeypatch.setenv(
        "PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"
    )
    final = tmp_path / "downloads" / "result.bin"
    manager = RemoteTransferManager(tmp_path / "session")
    launched = manager.launch(
        host="researcher@oracle.example.invalid",
        remote_path="/data/result.bin",
        destination=final,
        expected_sha256=hashlib.sha256(b"verified-transfer").hexdigest(),
    )
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        transfer = next(
            item
            for item in manager.snapshot()["transfers"]
            if item["transfer_id"] == launched["transfer_id"]
        )
        if transfer["status"] in {"complete", "failed", "interrupted"}:
            break
        time.sleep(0.05)
    else:
        pytest.fail("verified background transfer did not finish")

    assert transfer["status"] == "complete"
    assert transfer["progress_current"] == 2
    assert final.read_bytes() == b"verified-transfer"
