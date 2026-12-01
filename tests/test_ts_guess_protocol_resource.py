"""A frozen TS request must also work without a private repository checkout."""

import hashlib
import importlib
from pathlib import Path

import pytest

import matrix_gui
from matrix_gui import ts_guess_protocol as protocol


def test_ts_protocol_is_a_byte_pinned_installed_package_resource():
    path = protocol.ts_exploration_protocol_path()
    assert path.resolve().is_relative_to(Path(matrix_gui.__file__).resolve().parent)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == protocol.TS_EXPLORATION_PROTOCOL_SHA256


def test_ts_protocol_resource_matches_the_existing_scientific_document():
    original = Path(__file__).resolve().parents[1] / "docs/science" / protocol.TS_EXPLORATION_PROTOCOL_FILENAME
    assert protocol.ts_exploration_protocol_path().read_bytes() == original.read_bytes()


def test_missing_installed_protocol_never_falls_back_to_a_checkout(tmp_path, monkeypatch):
    monkeypatch.setattr(protocol.resources, "files", lambda _: tmp_path)
    with pytest.raises(RuntimeError, match="missing"):
        protocol.ts_exploration_protocol_path()


def test_modified_installed_protocol_is_rejected(tmp_path, monkeypatch):
    path = tmp_path / "data" / protocol.TS_EXPLORATION_PROTOCOL_FILENAME
    path.parent.mkdir()
    path.write_text("unapproved change\n")
    monkeypatch.setattr(protocol.resources, "files", lambda _: tmp_path)
    with pytest.raises(RuntimeError, match="changed in place"):
        protocol.ts_exploration_protocol_path()


@pytest.mark.parametrize("name", [
    "ts_guess_relaxed_scan", "ts_guess_endpoint_optimization", "ts_guess_endpoint_audit",
    "ts_guess_endpoint_hessian_audit", "ts_guess_exploitation", "ts_guess_freezing_string",
    "ts_guess_complete_string",
])
def test_every_ts_phase_uses_the_same_installed_protocol_owner(name):
    module = importlib.import_module(f"matrix_gui.{name}")
    assert module.ts_exploration_protocol_path is protocol.ts_exploration_protocol_path
    source = Path(module.__file__).read_text()
    assert "parents[4]" not in source
