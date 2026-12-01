from __future__ import annotations

import json

from matrix_gui.owner_engines.keymaker_pipeline import KeymakerPipeline


def test_keymaker_reads_oracle_remote_state_sidecar_when_result_is_not_promoted(tmp_path):
    pipeline = KeymakerPipeline(tmp_path / "project")
    entry = pipeline.state.menus["exploitation"]
    result = tmp_path / "project" / "exploitation-result.json"
    result.parent.mkdir(parents=True, exist_ok=True)
    entry.result_path = str(result)
    sidecar = result.with_name("job-state.json")
    sidecar.write_text(
        json.dumps({
            "schema": "matrix.remote_job_state.v1",
            "status": "COMPLETED",
            "job": "test",
            "engine": "gdv32",
            "pid": 123,
            "workdir": str(result.parent),
            "input": str(result.parent / "input.gjf"),
            "updated_epoch": 1,
        }),
        encoding="utf-8",
    )

    snapshot = pipeline.refresh_menu_result("exploitation")

    assert snapshot["menus"]["exploitation"]["status"] == "completed"
    assert "completato" in snapshot["menus"]["exploitation"]["message"]
