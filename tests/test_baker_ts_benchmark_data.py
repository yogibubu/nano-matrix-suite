from __future__ import annotations

from pathlib import Path
import re
import tomllib

import numpy as np
import pytest

from matrix_chem import read_xyz


ROOT = Path(__file__).resolve().parents[1]
BAKER_TS = ROOT / "benchmarks" / "smith" / "baker_ts"


def test_baker_ts_repository_contains_exact_numbered_source_geometries() -> None:
    manifest = tomllib.loads((BAKER_TS / "manifest.toml").read_text(encoding="utf-8"))
    cases = manifest["cases"]

    assert manifest["schema"] == "matrix.benchmark.baker_ts.v1"
    assert manifest["exclude_downhill_variants"] is True
    assert [case["id"] for case in cases] == list(range(1, 26))
    assert len(tuple((BAKER_TS / "geometries").glob("*.xyz"))) == 25
    assert not tuple((BAKER_TS / "geometries").glob("*downhill*"))


def test_baker_ts_charge_and_multiplicity_are_explicit_and_consistent() -> None:
    manifest = tomllib.loads((BAKER_TS / "manifest.toml").read_text(encoding="utf-8"))

    for case in manifest["cases"]:
        path = BAKER_TS / case["geometry"]
        geometry = read_xyz(path)
        match = re.fullmatch(
            r"Baker TS (?P<id>[0-9]{2}); charge=(?P<charge>[+-]?[0-9]+); "
            r"multiplicity=(?P<multiplicity>[1-9][0-9]*); "
            r"source=(?P<source>[^;]+)"
            r"(?:; geometry_protocol=(?P<geometry_protocol>[a-z0-9_]+))?",
            geometry.comment,
        )

        assert match is not None
        assert int(match.group("id")) == case["id"]
        assert int(match.group("charge")) == case["charge"]
        assert int(match.group("multiplicity")) == case["multiplicity"]
        assert geometry.charge == case["charge"]
        assert geometry.multiplicity == case["multiplicity"]
        assert match.group("source") == case.get(
            "geometry_source",
            f"pysisyphus@{manifest['source_commit']}",
        )
        assert match.group("geometry_protocol") == case.get("geometry_protocol")

    electronic_states = {
        case["id"]: (case["charge"], case["multiplicity"])
        for case in manifest["cases"]
        if case["charge"] != 0 or case["multiplicity"] != 1
    }
    assert electronic_states == {
        4: (0, 2),
        5: (0, 2),
        8: (0, 2),
        16: (-1, 1),
        20: (1, 1),
    }


def test_baker_ts_geometry_protocols_are_explicit_and_restricted_to_source_data() -> None:
    manifest = tomllib.loads((BAKER_TS / "manifest.toml").read_text(encoding="utf-8"))
    conditioned = [case for case in manifest["cases"] if "geometry_protocol" in case]

    assert conditioned == [
        {
            "id": 10,
            "name": "tetrazine",
            "geometry": "geometries/10_tetrazine.xyz",
            "charge": 0,
            "multiplicity": 1,
            "geometry_source": "prior_search",
            "geometry_protocol": "near_ts_seed",
            "benchmark_marker": "*",
            "benchmark_scope": "optimization_from_near_ts_basin",
        },
        {
            "id": 11,
            "name": "trans_butadiene",
            "geometry": "geometries/11_trans_butadiene.xyz",
            "charge": 0,
            "multiplicity": 1,
            "geometry_protocol": "central_torsion_130",
            "central_torsion_atoms": [3, 1, 2, 4],
            "central_torsion_degrees": 130.0,
            "benchmark_marker": "*",
            "benchmark_scope": "optimization_from_near_ts_basin",
        }
    ]

    trajectory_case, torsion_case = conditioned
    trajectory_geometry = read_xyz(BAKER_TS / trajectory_case["geometry"])
    np.testing.assert_allclose(
        trajectory_geometry.coordinates_angstrom,
        np.asarray(
            (
                (1.310851, 0.631955, 0.161807),
                (0.425507, 1.348536, -0.128337),
                (1.194308, -0.762881, 0.062226),
                (-2.016656, 0.303884, 0.061906),
                (-0.051060, -1.145422, -0.085710),
                (-0.912607, -0.213309, -0.200128),
                (2.062050, -1.413074, 0.105162),
                (-2.536802, -0.185255, 0.916616),
            )
        ),
        rtol=0.0,
        atol=1.0e-12,
    )

    assert {
        case["id"] for case in manifest["cases"] if case.get("benchmark_marker") == "*"
    } == {10, 11}
    assert all(
        case["benchmark_scope"] == "optimization_from_near_ts_basin"
        for case in conditioned
    )

    case = torsion_case
    geometry = read_xyz(BAKER_TS / case["geometry"])
    atom_indices = np.asarray(case["central_torsion_atoms"], dtype=int) - 1
    p0, p1, p2, p3 = np.asarray(geometry.coordinates_angstrom)[atom_indices]
    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    b1 /= np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    torsion = np.degrees(np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w)))

    assert abs(torsion) == pytest.approx(case["central_torsion_degrees"], abs=5.0e-5)
