from pathlib import Path

from matrix_gui.owner_engines.keymaker_pipeline import keymaker_five_menu_protocol


ROOT = Path(__file__).resolve().parents[1]


def test_pipeline_presentation_is_bilingual_and_catalog_is_scrollable():
    protocol = keymaker_five_menu_protocol()["frozen_fragment_protocol"]
    for node in protocol["stage_graph"]:
        assert node["labels"]["it"]
        assert node["labels"]["en"]
    css = (ROOT / "packages/matrix-gui/src/matrix_gui/web/keymaker-modern.css").read_text(encoding="utf-8")
    assert ".km-catalog-dialog" in css
    assert "overflow-y: auto" in css
    assert ".km-catalog-grid" in css


def test_gui_declares_all_catalog_families_and_locales():
    html = (ROOT / "packages/matrix-gui/src/matrix_gui/web/index.html").read_text(encoding="utf-8")
    app = (ROOT / "packages/matrix-gui/src/matrix_gui/web/app.js").read_text(encoding="utf-8")
    for family in ("amino_acids", "aminoacidic_residues", "dna_bases", "sugars"):
        assert f'data-catalog-family="{family}"' in html
    assert 'localStorage.getItem("keymaker-locale")' in app
    assert "locale === 'it'" in app


def test_gui_does_not_expose_removed_unsaturated_chain_family():
    html = (ROOT / "packages/matrix-gui/src/matrix_gui/web/index.html").read_text(encoding="utf-8")
    app = (ROOT / "packages/matrix-gui/src/matrix_gui/web/app.js").read_text(encoding="utf-8")
    assert "unsaturated_chains" not in html
    assert "catalogUnsaturated" not in app
