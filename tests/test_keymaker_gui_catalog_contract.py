from __future__ import annotations

from pathlib import Path

from matrix_oracle import LCB26_CATALOG_FAMILIES, LCB26ExploitationCatalog


ROOT = Path(__file__).resolve().parents[1]


def test_gui_catalog_is_backend_driven_and_renders_provenance():
    javascript = (ROOT / "packages/matrix-gui/src/matrix_gui/web/app.js").read_text(encoding="utf-8")
    html = (ROOT / "packages/matrix-gui/src/matrix_gui/web/index.html").read_text(encoding="utf-8")
    menu = LCB26ExploitationCatalog(ROOT / "data/lcb26").menu()

    assert "renderLcb26FamilyControls" in javascript
    assert "qm-progress" in html
    assert "qm-metrics" in html
    assert "qm-events" in html
    assert "job.events" in javascript
    assert "job.telemetry.records" in javascript
    assert "controlQmJob" in javascript
    assert "qm-cancel" in html
    assert "qm-result-summary" in javascript
    assert "Object.entries(job.metrics)" in javascript
    assert "km-progress-indeterminate" in javascript
    assert "choice.provenance" in javascript
    assert '<select id="lcb26-family"></select>' in html
    assert not any(f'value="{family}"' in html for family in LCB26_CATALOG_FAMILIES)
    assert set(menu["families"]) == set(LCB26_CATALOG_FAMILIES)
    assert all(
        "provenance" in choice
        for family in menu["families"].values()
        for choice in family["choices"]
    )
