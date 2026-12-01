from pathlib import Path

import pytest

from matrix_core import build_reproducibility_manifest
from matrix_gui.owner_engines.keymaker_pipeline import KeymakerPipeline


def test_reproducibility_manifest_records_checksums_and_protocol(tmp_path: Path):
    source = tmp_path / "input.xyz"
    result = tmp_path / "result.json"
    source.write_text("H 0 0 0\n", encoding="utf-8")
    result.write_text("{}\n", encoding="utf-8")
    manifest = build_reproducibility_manifest(
        run_id="glycine-001",
        seed=123,
        input_paths=[source],
        output_paths=[result],
        checkpoints=[{"id": "cp-1", "status": "resolved"}],
        tool_versions={"ZAFF-fast": "test", "GDV32": "test"},
        completed_stages=["SENTINEL-basin-definition", "ZAFF-fast-GA"],
    )
    assert manifest["seed"] == 123
    assert manifest["inputs"][0]["sha256"]
    assert manifest["outputs"][0]["bytes"] == 3
    assert manifest["protocol_stages"][-1] == "ZAFF-fast-GA"


def test_reproducibility_manifest_rejects_out_of_order_stages(tmp_path: Path):
    with pytest.raises(ValueError, match="ordered frozen-protocol prefix"):
        build_reproducibility_manifest(
            run_id="bad",
            seed=1,
            completed_stages=["SENTINEL-basin-definition", "CYPHER-reduction-and-medoid-selection"],
        )


def test_menu_request_writes_reproducibility_manifest(tmp_path: Path):
    pipeline = KeymakerPipeline(tmp_path)
    (tmp_path / "seed.xyz").write_text("H 0 0 0\n", encoding="utf-8")
    pipeline.register_existing_input("exploration", role="system_geometry", path=str(tmp_path / "seed.xyz"))
    snapshot = pipeline.prepare_menu_request("exploration", options={"seed": 7})
    manifest = Path(snapshot["menus"]["exploration"]["request_path"]).with_name("reproducibility-manifest.json")
    assert manifest.is_file()
