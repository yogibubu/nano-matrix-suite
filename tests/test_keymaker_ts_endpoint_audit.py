from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from matrix_chem import write_xyz
from matrix_gui.ts_guess_endpoint_audit import (
    TS_ENDPOINT_AUDIT_CONTRACT,
    prepare_transition_state_endpoint_audit,
)


def test_prepare_endpoint_audit_freezes_exactly_two_gradients_without_launch(tmp_path):
    exploration = tmp_path / "exploration"
    exploration.mkdir()
    endpoints = []
    for label, distance in (("a", 0.7), ("b", 0.8)):
        path = exploration / f"minimum-{label}.xyz"
        write_xyz(path, ("H", "H"), np.asarray(((0.0, 0.0, 0.0), (distance, 0.0, 0.0))))
        endpoints.append(path)
    manifest = exploration / "guess-manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "scientific_path": "transition_state_search",
                "method": "GFN2-xTB",
                "canonical_endpoint_geometries": [str(path) for path in endpoints],
            }
        ),
        encoding="utf-8",
    )
    tier3 = exploration / "tier3-results.json"
    tier3.write_text(
        json.dumps({"status": "TIER3_INCOMPLETE_AT_SAFETY_BOUND"}), encoding="utf-8"
    )

    prepared = prepare_transition_state_endpoint_audit(manifest, tier3_result=tier3)
    request = json.loads(Path(prepared.request_path).read_text(encoding="utf-8"))

    assert request["contract"] == TS_ENDPOINT_AUDIT_CONTRACT
    assert request["options"] == ["--grad", "--gfn", "2"]
    assert request["maximum_energy_evaluations"] == 2
    assert request["maximum_gradient_evaluations"] == 2
    assert request["resources"]["concurrent_jobs"] == 2
    assert prepared.launch_plan.backend == "KEYMAKER/surface.endpoint_gradient_audit.v1/xtb"
    assert not (exploration / "endpoint-stationarity-audit" / "endpoint-audit-results.json").exists()
