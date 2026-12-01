from __future__ import annotations

import json
from pathlib import Path

from matrix_chem import read_xyz, write_xyz
from matrix_gui.ts_guess_endpoint_audit import TS_ENDPOINT_AUDIT_RESULT_SCHEMA
from matrix_gui.ts_guess_endpoint_optimization import (
    TS_ENDPOINT_OPTIMIZATION_CONTRACT,
    prepare_transition_state_endpoint_optimization,
)


ROOT = Path(__file__).resolve().parents[1]


def test_prepare_endpoint_optimization_preserves_symmetry_and_requires_hessians(tmp_path):
    exploration = tmp_path / "exploration"
    exploration.mkdir()
    source = ROOT / "benchmarks/link/noncovalent_optimizer_publication/water_dimer.xyz"
    endpoints = []
    for label in ("a", "b"):
        path = exploration / f"minimum-{label}.xyz"
        path.write_bytes(source.read_bytes())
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
    audit = exploration / "endpoint-audit-results.json"
    audit.write_text(
        json.dumps(
            {
                "schema": TS_ENDPOINT_AUDIT_RESULT_SCHEMA,
                "status": "ENDPOINT_REOPTIMIZATION_REQUIRED",
            }
        ),
        encoding="utf-8",
    )

    prepared = prepare_transition_state_endpoint_optimization(
        manifest,
        endpoint_audit_result=audit,
    )
    request = json.loads(Path(prepared.request_path).read_text(encoding="utf-8"))

    assert request["contract"] == TS_ENDPOINT_OPTIMIZATION_CONTRACT
    assert request["symmetry_policy"] == "PRESERVE_ORACLE_POINT_GROUP"
    assert request["exact_final_hessian_required"] is True
    assert request["charge"] == 0
    assert request["multiplicity"] == 1
    assert request["resources"]["concurrent_jobs"] == 2
    assert len(request["points"]) == 2
    assert all(point["active_coordinate_count"] > 0 for point in request["points"])
    assert not (
        exploration / "endpoint-minimum-optimization" / "endpoint-optimization-results.json"
    ).exists()


def test_prepare_endpoint_optimization_accepts_unqualified_candidates(tmp_path):
    exploration = tmp_path / "candidate-exploration"
    exploration.mkdir()
    source = ROOT / "benchmarks/link/noncovalent_optimizer_publication/water_dimer.xyz"
    endpoints = []
    for label in ("a", "b"):
        path = exploration / f"minimum-{label}.xyz"
        path.write_bytes(source.read_bytes())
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

    prepared = prepare_transition_state_endpoint_optimization(manifest)
    request = json.loads(Path(prepared.request_path).read_text(encoding="utf-8"))

    assert request["contract"] == TS_ENDPOINT_OPTIMIZATION_CONTRACT
    assert request["endpoint_input_status"] == "UNQUALIFIED_ENDPOINT_CANDIDATES"
    assert request["endpoint_audit_result"] is None
    assert request["exact_final_hessian_required"] is True


def test_prepare_endpoint_optimization_preserves_manifest_electronic_state(tmp_path):
    exploration = tmp_path / "charged-exploration"
    exploration.mkdir()
    source = read_xyz(ROOT / "benchmarks/link/noncovalent_optimizer_publication/water_dimer.xyz")
    endpoints = []
    for label in ("a", "b"):
        path = exploration / f"minimum-{label}.xyz"
        write_xyz(
            path,
            source.atoms,
            source.coordinates_angstrom,
            comment="charged endpoint; charge=-1; multiplicity=2",
        )
        endpoints.append(path)
    manifest = exploration / "guess-manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "scientific_path": "transition_state_search",
                "method": "GFN2-xTB",
                "charge": -1,
                "multiplicity": 2,
                "canonical_endpoint_geometries": [str(path) for path in endpoints],
            }
        ),
        encoding="utf-8",
    )

    prepared = prepare_transition_state_endpoint_optimization(manifest)
    request = json.loads(Path(prepared.request_path).read_text(encoding="utf-8"))

    assert (request["charge"], request["multiplicity"]) == (-1, 2)
    assert all(
        (point["charge"], point["multiplicity"]) == (-1, 2)
        for point in request["points"]
    )
