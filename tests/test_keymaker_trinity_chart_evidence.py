from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import tarfile

import pytest

from matrix_gui.keymaker_cli import run
from matrix_trinity.keymaker_chart_evidence import validate_chart_evidence


def _fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    payload = b"saved electronic derivative"
    embedded = {
        "schema": "matrix.trinity.formic-electronic-stencil.v1",
        "files": {"monomer/point": {
            "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()
        }},
    }
    archive = tmp_path / "stencil.tar.gz"
    with tarfile.open(archive, "w:gz") as packed:
        for name, data in (
            ("monomer/point", payload),
            ("manifest.json", json.dumps(embedded).encode()),
        ):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            packed.addfile(info, io.BytesIO(data))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        **embedded, "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest()
    }))
    source = tmp_path / "source.json"
    source.write_text("{}")
    from matrix_trinity.coordinate_gauge import assess_large_amplitude_dvr

    diagnostic = assess_large_amplitude_dvr(
        mode=0, harmonic_cm=100.0,
        potential_intermode_norm_native_cm=1.0,
        potential_intermode_norm_reference_cm=2.0,
        dvr_levels_relative_cm=[0.0, 95.0, 190.0],
        path_mode_overlap=0.99,
        grid_gap_difference_cm=0.02,
        grid_ir_difference_km_mol=0.03,
    )
    diagnostic["source"] = {"dvr": {
        "file": source.name,
        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    }}
    report = tmp_path / "report.json"
    report.write_text(json.dumps(diagnostic))
    return archive, manifest, report


def test_chart_evidence_verifies_archive_and_dvr(tmp_path: Path):
    archive, manifest, report = _fixture(tmp_path)
    result = validate_chart_evidence(
        archive=archive, manifest=manifest,
        large_amplitude_modes=(0,), dvr_reports=(report,),
    )
    assert result["passed"]
    assert result["electronic_stencil"]["files_verified"] == 1
    assert result["large_amplitude_dvr"][0]["mode_one_based"] == 1
    assert run(["--trinity-chart-evidence-check", "--trinity-stencil-archive",
                str(archive), "--trinity-stencil-manifest", str(manifest),
                "--trinity-large-amplitude-mode", "1",
                "--trinity-dvr-report", str(report)]) == 0


def test_chart_evidence_rejects_tampering_and_missing_dvr(tmp_path: Path):
    archive, manifest, report = _fixture(tmp_path)
    with pytest.raises(ValueError, match="one DVR"):
        validate_chart_evidence(large_amplitude_modes=(0,))
    with pytest.raises(ValueError, match="does not cover"):
        validate_chart_evidence(large_amplitude_modes=(1,), dvr_reports=(report,))
    broken = json.loads(report.read_text())
    broken["passed"] = True
    broken["grid_gap_difference_cm"] = 0.5
    report.write_text(json.dumps(broken))
    with pytest.raises(ValueError, match="inconsistent"):
        validate_chart_evidence(large_amplitude_modes=(0,), dvr_reports=(report,))
    changed = json.loads(manifest.read_text())
    changed["files"]["monomer/point"]["sha256"] = "0" * 64
    manifest.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="embedded electronic stencil manifest"):
        validate_chart_evidence(archive=archive, manifest=manifest)
    archive.write_bytes(archive.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="archive checksum"):
        validate_chart_evidence(archive=archive, manifest=manifest)
