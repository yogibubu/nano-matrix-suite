import importlib
import json
import socket

import pytest


def test_installed_contact_and_capture_routes():
    from matrix_core import load_keymaker_protocol_library
    from matrix_core.calculation_protocols import load_calculation_protocol_atlas
    library = load_keymaker_protocol_library()
    atlas = load_calculation_protocol_atlas()
    for identifier, action, calculation in [
        ("zaff-contact-field.v1", "architect.contact_field", "field.fit.v1"),
        ("bane-qualified-capture.v2", "bane.qualified_capture", "kinetics.capture.v1"),
    ]:
        manifest = next(m for m in library.manifests if m.protocol_id == identifier)
        assert callable(getattr(importlib.import_module(manifest.owner_api), manifest.action))
        assert atlas.resolve_keymaker_action("prediction_assignment", action).protocol_id == calculation


def test_contact_protocol_rejects_wrong_host_before_loading_data(tmp_path):
    from matrix_architect.contact_field_protocol import run_contact_field_protocol
    p = tmp_path / "request.json"
    p.write_text(json.dumps(dict(schema="matrix.architect.contact_field_request.v1", compute_host="not-this-host.invalid")))
    with pytest.raises(ValueError, match="remote host"):
        run_contact_field_protocol(p)


def test_contact_protocol_rejects_modified_input(tmp_path):
    from matrix_architect.contact_field_protocol import run_contact_field_protocol
    (tmp_path / "model.json").write_text("{}")
    p = tmp_path / "request.json"
    p.write_text(json.dumps(dict(schema="matrix.architect.contact_field_request.v1", compute_host=socket.getfqdn(), input_sha256={"model.json": "0" * 64})))
    with pytest.raises(ValueError, match="changed contact-field input"):
        run_contact_field_protocol(p)


def test_surface_interval_comes_from_field_not_a_molecule_specific_constant():
    import numpy as np
    from matrix_kinetics.qualified_capture import _qualified_surface_radii
    record=dict(contact_scan_patches=[dict(response=dict(radii=[1.3, 2.])), dict(response=dict(radii=[1.7, 2.5]))])
    np.testing.assert_array_equal(_qualified_surface_radii([1.7, 2.1, 4.], record), [1.7, 2.1, 4.])
    with pytest.raises(ValueError, match="acquired field"):
        _qualified_surface_radii([1.6, 2.1], record)
    with pytest.raises(ValueError): _qualified_surface_radii([2., float('nan')], record)
