import json
from pathlib import Path

import numpy as np

from matrix_oracle import INITIAL_STRUCTURE_SCHEMA, prepare_initial_structure, refine_structure
from matrix_oracle.initial_structure import (
    _constitutional_topology_gate,
    _lcb26_donor_catalog,
    _ring_interface_score,
    _ring_interface_signatures,
)
from matrix_oracle.lcb26 import query_lcb26


ROOT = Path(__file__).resolve().parents[1]
LCB26 = ROOT / "data" / "lcb26"


def test_lcb26_donor_catalog_is_shared_and_element_indexed() -> None:
    first = _lcb26_donor_catalog(LCB26)
    second = _lcb26_donor_catalog(LCB26)

    assert first is second
    assert len(first.records) == len(query_lcb26(LCB26))
    assert first.atoms_by_element["N"]
    assert first.bonds_by_elements[("C", "N")]
    assert first.angles_by_elements[("C", "C", "N")]
    compiled_ring_systems = [
        system
        for _row, _record, topology in first.records
        for system in topology.systems
    ]
    assert compiled_ring_systems
    assert all(system.graph.natoms == len(system.atoms) for system in compiled_ring_systems)
    assert all(system.interface_signatures.keys() == system.atoms for system in compiled_ring_systems)


def test_ring_mapping_prefers_the_matching_substituent_interface() -> None:
    ring = {0, 1, 2, 3, 4, 5}
    ring_edges = {
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
        (4, 5),
        (0, 5),
    }
    bonds = ring_edges | {(0, 6)}
    atoms = ("C", "C", "C", "C", "C", "C", "O")
    identity = {index: index for index in ring}
    shifted = {index: (index + 1) % 6 for index in ring}
    signatures = _ring_interface_signatures(ring, bonds, atoms, {})

    assert _ring_interface_score(
        identity,
        target_signatures=signatures,
        donor_signatures=signatures,
    ) == (1, 0)
    assert _ring_interface_score(
        shifted,
        target_signatures=signatures,
        donor_signatures=signatures,
    ) == (0, 2)


def test_initial_structure_smiles_uses_lcb26_and_closes(tmp_path: Path) -> None:
    result = prepare_initial_structure("NCC(=O)O", tmp_path / "glycine.xyz", lcb26_root=LCB26)
    assert result.schema == INITIAL_STRUCTURE_SCHEMA
    assert result.source_kind == "smiles"
    assert result.donor_count == len(query_lcb26(LCB26))
    assert result.corrected_bond_count > 0
    assert result.closure_converged
    assert Path(result.output_xyzin).is_file()
    report = json.loads(Path(result.report).read_text(encoding="utf-8"))
    assert report["protocol"]["ordered_stages"] == [
        "SWITCH_CONSTITUTION_OR_SUPPLIED_XYZ",
        "ORACLE_LCB26_COMPLETE_RING_TRANSFER",
        "ORACLE_LCB26_LOCAL_BOND_ANGLE_SELECTION",
        "MATRIX_CHEM_WEIGHTED_WILSON_B_CLOSURE",
        "ORACLE_CONSTITUTION_AND_RING_GATES",
        "SMITH_SONIC_CONSTRUCTION",
        "ARCHITECT_ZAFF_FAST_SOFT_EXOCYCLIC_RELAXATION",
    ]
    assert report["protocol"]["torsion_classification_authority"] == "SMITH_SONIC_FAMILY"
    assert report["donor_audit"]["stage_gates"]["constitutional_topology"] == "PASS"


def test_constitution_gate_includes_disconnected_explicit_atoms() -> None:
    gate = _constitutional_topology_gate(
        np.asarray(((0.0, 0.0, 0.0), (1.4, 0.0, 0.0))),
        (6, 6),
        (),
        constitutional_atom_count=2,
    )

    assert gate["status"] == "FAIL"
    assert gate["spurious_bonds"] == [[0, 1]]


def test_declared_exceptions_select_the_frozen_correction_modes(tmp_path: Path) -> None:
    pl2 = prepare_initial_structure(
        "NCC(=O)O", tmp_path / "pl2.xyz", lcb26_root=LCB26, declared_level="PL2 valence only"
    )
    l1 = prepare_initial_structure(
        "NCC(=O)O", tmp_path / "l1.xyz", lcb26_root=LCB26, declared_level="L1"
    )
    assert pl2.correction_mode == "CV_ONLY"
    assert l1.correction_mode == "INITIAL_L1_SEED"


def test_refine_structure_reports_lcb26_donors_and_rotational_constants(tmp_path: Path) -> None:
    result = refine_structure("NCC(=O)O", tmp_path / "refined.xyz", lcb26_root=LCB26)
    assert result.schema == "matrix.oracle.refine_structure.v1"
    assert len(result.fragments) == 5
    assert len(result.rotational_constants_MHz) == 3
    assert all(value >= 0.0 for value in result.rotational_constants_MHz)
    assert Path(result.report).is_file()
