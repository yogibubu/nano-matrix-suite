from __future__ import annotations

import json

import pytest

from matrix_gui.keymaker_exploitation import prepare_exploitation_input


def _request(root, xyz):
    source = root / "input.xyz"
    source.write_text(xyz, encoding="utf-8")
    request = root / "request.json"
    request.write_text(
        json.dumps(
            {
                "inputs": [{"role": "system_geometry", "path": str(source)}],
                "options": {
                    "qm_program": "pyscf",
                    "optimizer": "link",
                    "cpu_cores": 1,
                    "memory_gb": 1,
                },
                "species": [{"charge": 0, "multiplicity": 1}],
            }
        ),
        encoding="utf-8",
    )
    return request


def test_keymaker_qm_preflight_records_formula_and_warnings(tmp_path):
    request = _request(tmp_path, "2\nH2\nH 0 0 -0.35\nH 0 0 0.35\n")
    prepared = prepare_exploitation_input(request)
    launch = json.loads((prepared.parent / "launch-spec.json").read_text(encoding="utf-8"))
    assert launch["geometry_preflight"]["status"] == "PASS"
    assert launch["geometry_preflight"]["formula"] == "H2"


def test_keymaker_qm_preflight_blocks_coincident_atoms(tmp_path):
    request = _request(tmp_path, "2\ninvalid\nH 0 0 0\nH 0 0 0\n")
    with pytest.raises(ValueError, match="QM geometry preflight failed"):
        prepare_exploitation_input(request)


def test_keymaker_qm_preflight_blocks_topology_mismatch(tmp_path):
    request = _request(tmp_path, "3\nwrong topology\nC 0 0 0\nC 0 0 1.4\nO 0 0 2.8\n")
    payload = json.loads(request.read_text(encoding="utf-8"))
    payload["expected_smiles"] = "C=O"
    request.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="QM topology preflight failed"):
        prepare_exploitation_input(request)
