from __future__ import annotations

from importlib.resources import files
import json

import numpy as np
import pytest

from matrix_oracle import (
    HydrogenBondTrainingComplex,
    OracleElectronicPopulationWorkflow,
    build_hbond_training_geometry,
    extended_hbond_transfer_complexes,
    formaldehyde_homodimer_control,
    hydrogen_bond_strength,
    load_standard_hbond_response_library,
    resident_hbond_response_contacts,
    standard_hbond_training_complexes,
    standard_hbond_training_molecules,
    prepare_oracle_electrostatics,
)
from matrix_qm import QMPopulationObservables
from matrix_oracle.electronic_population import _def2_ecp_mapping


def test_pyscf_def2_ecp_mapping_targets_only_rb_through_rn():
    assert _def2_ecp_mapping(
        ("H", "Cl", "Pt", "Pt"),
        (1, 17, 78, 78),
        "def2-TZVP",
    ) == {"Pt": "def2-TZVP"}
    assert _def2_ecp_mapping(("Fe",), (26,), "def2-TZVP") == {}


def test_extended_hbond_set_balances_the_fixed_twenty_class_table():
    rows = extended_hbond_transfer_complexes()
    assert len(rows) == 50
    assert len({row.identifier for row in rows}) == 50

    donor_class = {
        "water": "OH",
        "methanol": "OH",
        "ammonia": "NH",
        "methylamine": "NH",
        "formamide": "NH",
        "hydrogen_sulfide": "SH",
        "methanethiol": "SH",
        "phosphine": "PH",
        "methylphosphine": "PH",
    }
    acceptor_class = {
        "water": "O",
        "methanol": "O",
        "ammonia": "N",
        "methylamine": "N",
        "formaldehyde": "C=O",
        "formamide": "C=O",
        "hydrogen_sulfide": "S",
        "methanethiol": "S",
        "phosphine": "P",
        "methylphosphine": "P",
    }
    counts = {
        (donor, acceptor): 1
        for donor in ("OH", "NH", "SH", "PH")
        for acceptor in ("O", "N", "C=O", "S", "P")
    }
    for row in rows:
        key = (
            donor_class[row.donor_molecule],
            acceptor_class[row.acceptor_molecule],
        )
        counts[key] += 1
    assert min(counts.values()) == 3
    assert max(counts.values()) == 5


def test_resident_hbond_table_is_averaged_without_growing_beyond_twenty_cells():
    payload = json.loads(
        files("matrix_chem")
        .joinpath("data/hbond_charge_response_l0.json")
        .read_text(encoding="utf-8")
    )
    assert payload["schema"] == "matrix.oracle.hbond_training.v2"
    assert payload["aggregation_contract"]["parameter_table_shape"] == [4, 5]
    assert payload["aggregation_contract"]["total_observations"] == 320
    assert len(payload["calibrations"]) == 20
    assert {
        record["observation_count"] for record in payload["calibrations"]
    } == {16}
    for record in payload["calibrations"]:
        statistics = record["aggregation"]["statistics"]
        assert record["charge_transfer_e"] == pytest.approx(
            statistics["charge_transfer_e"]["mean"]
        )
        assert record["donor_polarization_displaced_charge_e"] == pytest.approx(
            statistics["donor_polarization_displaced_charge_e"]["mean"]
        )
        assert record["acceptor_polarization_displaced_charge_e"] == pytest.approx(
            statistics["acceptor_polarization_displaced_charge_e"]["mean"]
        )
    with pytest.raises(ValueError, match="same length"):
        _def2_ecp_mapping(("Pt",), (), "def2-TZVP")


def test_standard_hbond_training_catalogue_spans_n_o_p_s():
    molecules = standard_hbond_training_molecules()
    complexes = standard_hbond_training_complexes()

    assert set(molecules) == {
        "water",
        "ammonia",
        "formaldehyde",
        "hydrogen_sulfide",
        "phosphine",
    }
    assert len(complexes) == 20
    assert {item.donor_molecule for item in complexes} == {
        "water",
        "ammonia",
        "hydrogen_sulfide",
        "phosphine",
    }
    assert {item.acceptor_molecule for item in complexes} == set(molecules)
    assert formaldehyde_homodimer_control().role.startswith("WEAK_CH_O_CONTROL")


def test_rigid_training_geometry_has_requested_distance_and_angle():
    geometry = build_hbond_training_geometry(
        HydrogenBondTrainingComplex(
            identifier="water_to_formaldehyde",
            donor_molecule="water",
            acceptor_molecule="formaldehyde",
        ),
        hydrogen_acceptor_distance_angstrom=2.10,
        dha_angle_degrees=150.0,
    )
    xyz = geometry.coordinates_angstrom
    distance = np.linalg.norm(xyz[geometry.acceptor] - xyz[geometry.hydrogen])
    left = xyz[geometry.donor] - xyz[geometry.hydrogen]
    right = xyz[geometry.acceptor] - xyz[geometry.hydrogen]
    angle = np.degrees(
        np.arccos(np.dot(left, right) / np.linalg.norm(left) / np.linalg.norm(right))
    )

    assert distance == pytest.approx(2.10, abs=1.0e-12)
    assert angle == pytest.approx(150.0, abs=1.0e-10)
    assert hydrogen_bond_strength(
        xyz,
        donor=geometry.donor,
        hydrogen=geometry.hydrogen,
        acceptor=geometry.acceptor,
    ) < 1.0


class _CountingBackend:
    name = "counting-test"

    def __init__(self) -> None:
        self.calls = 0

    def calculate(self, atoms, coordinates_angstrom, *, charge, multiplicity, request):
        self.calls += 1
        count = len(atoms)
        values = np.zeros(count)
        return (
            QMPopulationObservables(
                hirshfeld_charges=values,
                cm5_charges=values,
                mayer_bond_orders=np.zeros((count, count)),
                electron_count=float(sum({"H": 1, "O": 8}[atom] for atom in atoms)),
                charge=float(charge),
            ),
            -1.0,
            True,
        )


def test_oracle_population_workflow_owns_and_reuses_atomic_cache(tmp_path):
    backend = _CountingBackend()
    workflow = OracleElectronicPopulationWorkflow(
        backend,
        cache_directory=tmp_path,
    )
    geometry = standard_hbond_training_molecules()["water"]
    first = workflow.calculate(
        "water-first",
        geometry.atoms,
        geometry.coordinates_angstrom,
    )
    second = workflow.calculate(
        "water-second",
        geometry.atoms,
        geometry.coordinates_angstrom,
    )

    assert backend.calls == 1
    assert first.cache_key == second.cache_key
    assert second.backend == "counting-test"


def test_resident_library_instantiates_index_independent_water_rule():
    specification = standard_hbond_training_complexes()[0]
    geometry = build_hbond_training_geometry(specification)
    contacts = resident_hbond_response_contacts(
        (8, 1, 1, 8, 1, 1),
        geometry.coordinates_angstrom,
        ((0, 1), (0, 2), (3, 4), (3, 5)),
    )
    library = load_standard_hbond_response_library()

    assert len(library.templates) == 20
    assert len(contacts) == 1
    assert contacts[0].label == "water_OH...water_O"
    assert contacts[0].donor == geometry.donor
    assert contacts[0].hydrogen == geometry.hydrogen
    assert contacts[0].acceptor == geometry.acceptor
    assert sum(value for _atom, value in contacts[0].donor_polarization_response_e) == pytest.approx(0.0)
    assert sum(value for _atom, value in contacts[0].acceptor_polarization_response_e) == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("donor_name", "acceptor_name"),
    (
        ("water", "hydrogen_sulfide"),
        ("hydrogen_sulfide", "water"),
        ("water", "phosphine"),
        ("phosphine", "water"),
    ),
)
def test_resident_library_instantiates_phosphorus_and_sulfur_rules(
    donor_name,
    acceptor_name,
):
    catalogue = standard_hbond_training_molecules()
    specification = next(
        item
        for item in standard_hbond_training_complexes()
        if item.donor_molecule == donor_name
        and item.acceptor_molecule == acceptor_name
    )
    geometry = build_hbond_training_geometry(specification)
    donor = catalogue[donor_name]
    acceptor = catalogue[acceptor_name]
    offset = len(donor.atoms)
    bonds = donor.bonds + tuple(
        (offset + left, offset + right) for left, right in acceptor.bonds
    )
    atomic_numbers = {"H": 1, "C": 6, "N": 7, "O": 8, "P": 15, "S": 16}
    contacts = resident_hbond_response_contacts(
        tuple(atomic_numbers[atom] for atom in geometry.atoms),
        geometry.coordinates_angstrom,
        bonds,
    )

    assert len(contacts) == 1
    assert contacts[0].donor == geometry.donor
    assert contacts[0].hydrogen == geometry.hydrogen
    assert contacts[0].acceptor == geometry.acceptor


def test_oracle_applies_resident_hbond_polarization_and_transfer_automatically():
    geometry = build_hbond_training_geometry(standard_hbond_training_complexes()[0])
    result = prepare_oracle_electrostatics(
        (8, 1, 1, 8, 1, 1),
        geometry.coordinates_angstrom,
    )

    assert len(result.perceived_hydrogen_bonds) == 1
    assert result.perceived_hydrogen_bonds[0].response_resolved
    assert np.linalg.norm(result.hydrogen_bond_polarization_e) > 0.0
    assert np.linalg.norm(result.hydrogen_bond_charge_transfer_e) > 0.0
    np.testing.assert_allclose(
        result.physical_charges_e,
        result.intrinsic_charges_e
        + result.hydrogen_bond_polarization_e
        + result.hydrogen_bond_charge_transfer_e,
        atol=1.0e-14,
    )


def _pairwise_distances(coordinates: np.ndarray) -> np.ndarray:
    delta = coordinates[:, None, :] - coordinates[None, :, :]
    return np.linalg.norm(delta, axis=2)
