from __future__ import annotations

import json
import os
from pathlib import Path

from matrix_oracle.lcb26 import (
    LCB26ReferenceError,
    load_lcb26_harmonic_record,
    load_lcb26_l1_geometry,
    load_lcb26_reference,
    query_lcb26,
    query_lcb26_l1_geometry,
)


def _library(root: Path) -> tuple[Path, dict[str, object]]:
    enriched = root / "enriched"
    records = enriched / "L2"
    records.mkdir(parents=True)
    record = {
        "identifier": "LCB26:L2:ac-gly-nh2-c5",
        "atoms": ["C", "C", "N", "O"],
        "coordinates_angstrom": [[0.0, 0.0, 0.0]] * 4,
    }
    record_path = records / "ac-gly-nh2-c5.cm5_mayer.json"
    record_path.write_text(json.dumps(record), encoding="utf-8")
    row = {
        "identifier": record["identifier"],
        "name": "Ac-Gly-NH2 C5",
        "normalized_aliases": [
            "lcb26 l2 ac gly nh2 c5",
            "ac gly nh2 c5",
            "glycine dipeptide analogue c5",
        ],
        "canonical_smiles": "C(=O)(C)NCC(=O)N",
        "formula": "C4H8N2O2",
        "dataset": "L2",
        "electronic_level": "L0",
        "elements": ["C", "H", "N", "O"],
        "element_counts": {"C": 4, "H": 8, "N": 2, "O": 2},
        "charge": 0,
        "multiplicity": 1,
        "open_shell": False,
        "atom_count": 16,
        "heavy_atom_count": 8,
        "ring_count": 0,
        "record_path": str(record_path.relative_to(root)),
    }
    (enriched / "index.json").write_text(
        json.dumps({"records": [row]}), encoding="utf-8"
    )
    return record_path, row


def test_oracle_lcb26_query_supports_the_unified_selectors(tmp_path: Path) -> None:
    _library(tmp_path)

    selected = query_lcb26(tmp_path, alias="glycine dipeptide analogue c5")
    assert selected
    selected[0]["element_counts"]["C"] = 99
    assert query_lcb26(tmp_path)[0]["element_counts"]["C"] == 4
    assert query_lcb26(
        tmp_path,
        dataset="l2",
        electronic_level="l0",
        elements=("N", "O"),
        element_counts={"C": 4},
        charge=0,
        multiplicity=1,
        open_shell=False,
        atom_count=16,
        heavy_atom_count=8,
        ring_count=0,
        contains="dipeptide",
    )
    assert query_lcb26(tmp_path, limit=0) == ()


def test_oracle_lcb26_record_cache_is_revision_aware_and_isolated(tmp_path: Path) -> None:
    record_path, row = _library(tmp_path)

    first = load_lcb26_reference(tmp_path, row)
    first["atoms"][0] = "X"
    assert load_lcb26_reference(tmp_path, row)["atoms"][0] == "C"

    changed = json.loads(record_path.read_text(encoding="utf-8"))
    changed["name"] = "revised"
    record_path.write_text(json.dumps(changed), encoding="utf-8")
    assert load_lcb26_reference(tmp_path, row)["name"] == "revised"


def test_oracle_l1_geometry_archive_is_separate_from_electronic_query(tmp_path: Path) -> None:
    archive = tmp_path / "l1_geometries" / "records"
    archive.mkdir(parents=True)
    xyz = "3\nL1 seed\nC 0 0 0\nN 0 0 1\nH 0 1 0\n"
    (archive / "glycine_l1.xyz").write_text(xyz, encoding="utf-8")
    (tmp_path / "l1_geometries" / "manifest.json").write_text(
        json.dumps({
            "schema": "matrix.lcb26.l1_geometry_archive.v1",
            "reference_level": "L2",
            "records": [{
                "identifier": "glycine_l1",
                "file": "records/glycine_l1.xyz",
                "dispersion": "D4",
                "atom_count": 3,
            }],
        }), encoding="utf-8"
    )
    rows = query_lcb26_l1_geometry(tmp_path, elements=("C", "N"), dispersion="d4")
    assert len(rows) == 1
    assert rows[0]["dataset"] == "L1_GEOMETRY"
    loaded = load_lcb26_l1_geometry(tmp_path, rows[0])
    assert loaded["cm5_mayer_imported"] is False
    assert "geometry_xyz" in loaded
    (tmp_path / "enriched").mkdir()
    (tmp_path / "enriched" / "index.json").write_text(json.dumps({"records": []}), encoding="utf-8")
    assert query_lcb26(tmp_path) == ()


def test_oracle_harmonic_record_loader_certifies_order_frame_and_hessian(tmp_path: Path) -> None:
    harmonic = tmp_path / "harmonic" / "MP2_def2-TZVP"
    harmonic.mkdir(parents=True)
    parent = {
        "identifier": "LCB26:PCS2:water",
        "atoms": ["O", "H", "H"],
        "vibro_rotational_records": [{
            "identifier": "LCB26:PCS2:water:MP2-def2-TZVP-harmonic",
            "path": "harmonic/MP2_def2-TZVP/water.json",
            "method": "MP2",
            "basis": "def2-TZVP",
        }],
    }
    dimension = 9
    payload = {
        "schema": "matrix.lcb26.harmonic_record.v1",
        "identifier": "LCB26:PCS2:water:MP2-def2-TZVP-harmonic",
        "parent_identifier": parent["identifier"],
        "target_quantity": "MP2/def2-TZVP harmonic force field; not experimental fundamentals",
        "electronic_structure": {"method": "MP2", "basis": "def2-TZVP"},
        "atoms": parent["atoms"],
        "atom_map": {"lcb26_to_mp2_one_based": [1, 2, 3]},
        "frame": {"row_vector_rotation_source_to_stored": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]},
        "mp2_optimized_coordinates_angstrom_in_lcb26_frame": [[0, 0, 0], [1, 0, 0], [-1, 0, 0]],
        "cartesian_hessian": {
            "units": "hartree/bohr^2",
            "dimension": dimension,
            "values": [[1.0 if i == j else 0.0 for j in range(dimension)] for i in range(dimension)],
        },
    }
    path = harmonic / "water.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    loaded = load_lcb26_harmonic_record(
        tmp_path, parent, method="mp2", basis="def2-tzvp"
    )
    assert loaded["atoms"] == ["O", "H", "H"]
    loaded["atoms"][0] = "X"
    assert load_lcb26_harmonic_record(tmp_path, parent)["atoms"][0] == "O"

    original_stat = path.stat()
    payload["atom_map"]["lcb26_to_mp2_one_based"] = [2, 1, 3]
    path.write_text(json.dumps(payload), encoding="utf-8")
    os.utime(path, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    assert path.stat().st_size == original_stat.st_size
    try:
        load_lcb26_harmonic_record(tmp_path, parent)
    except LCB26ReferenceError as exc:
        assert "identity atom map" in str(exc)
    else:
        raise AssertionError("permuted harmonic atom map was accepted")


def test_repository_saccharin_harmonic_record_preserves_standard_lcb26_populations() -> None:
    root = Path(__file__).resolve().parents[1] / "data" / "lcb26"
    rows = query_lcb26(root, identifier="LCB26:PL2:saccharin")
    assert len(rows) == 1
    parent = load_lcb26_reference(root, rows[0])
    assert parent["electronic_level"]["method"] == "PBE0"
    assert parent["electronic_level"]["required_observables"] == [
        "CM5_CHARGES",
        "MAYER_BOND_ORDERS",
    ]
    harmonic = load_lcb26_harmonic_record(
        root, parent, method="MP2", basis="def2-TZVP"
    )
    assert harmonic["cartesian_hessian"]["dimension"] == 51
    assert len(harmonic["harmonic_frequencies_cm-1"]) == 45
    assert harmonic["harmonic_validation"]["lowest_mode_cm-1"] == -18.041685
    assert harmonic["rotational_spectroscopy"]["experimental_parent_B0_MHz"][2] == 579.4623
