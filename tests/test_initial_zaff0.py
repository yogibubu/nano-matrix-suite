import json
from pathlib import Path

import numpy as np

from matrix_architect import initial_zaff0
from matrix_architect import load_force_field
from matrix_chem import build_topology_objects, read_xyz, write_xyz
from matrix_chem.topology.elements import atomic_number
from matrix_oracle import (
    OracleElectronicPopulationWorkflow,
    PopulationFragmentResult,
    prepare_initial_structure,
)
from matrix_qm import QMPopulationObservables


ROOT = Path(__file__).resolve().parents[1]
LCB26 = ROOT / "data" / "lcb26"


class _AuditedFakeL0Backend:
    name = "TEST_L0_COMPLETE_CM5_MAYER"

    def __init__(self) -> None:
        self.calls = []

    def calculate(
        self,
        atoms,
        coordinates_angstrom,
        *,
        charge,
        multiplicity,
        request,
    ):
        labels = tuple(str(atom) for atom in atoms)
        coordinates = np.asarray(coordinates_angstrom, dtype=float).copy()
        self.calls.append(
            {
                "atoms": labels,
                "coordinates_angstrom": coordinates,
                "charge": int(charge),
                "multiplicity": int(multiplicity),
                "request": dict(request),
            }
        )
        natoms = len(labels)
        charges = np.full(natoms, float(charge) / natoms)
        mayer = np.full((natoms, natoms), 0.8)
        np.fill_diagonal(mayer, 0.0)
        electron_count = sum(int(atomic_number(atom) or 0) for atom in labels) - charge
        return (
            QMPopulationObservables(
                hirshfeld_charges=charges,
                cm5_charges=charges,
                mayer_bond_orders=mayer,
                electron_count=float(electron_count),
                charge=float(charge),
            ),
            -1.0,
            True,
        )


def _perceived_bonds(geometry):
    numbers = tuple(int(atomic_number(atom) or 0) for atom in geometry.atoms)
    _continuous, graph, _rings, _synthons, _aromaticity = build_topology_objects(
        geometry.coordinates_angstrom, numbers
    )
    return tuple(tuple(sorted(map(int, pair))) for pair in graph.bonds)


def test_initial_zaff0_runs_one_l0_population_on_final_smiles_geometry(tmp_path):
    backend = _AuditedFakeL0Backend()
    workflow = OracleElectronicPopulationWorkflow(backend)
    result = initial_zaff0.build_initial_geometry_and_zaff0(
        "O",
        tmp_path / "water.xyz",
        lcb26_root=LCB26,
        population_workflow=workflow,
    )

    assert result.complete
    assert result.population_mode == "FINAL_GEOMETRY_WHOLE_MOLECULE_L0"
    assert len(backend.calls) == 1
    final_geometry = read_xyz(result.geometry_xyz)
    np.testing.assert_allclose(
        backend.calls[0]["coordinates_angstrom"],
        final_geometry.coordinates_angstrom,
        atol=1.0e-12,
    )
    manifest = json.loads(Path(result.manifest).read_text(encoding="utf-8"))
    assert manifest["protocol"]["geometry_reopened_after_finalization"] is False
    assert manifest["protocol"]["synthon_recalculation"].startswith("ARCHITECT_")
    scientific = manifest["zaff_scientific_state"]
    pipeline = manifest["pipeline_scientific_state"]
    assert scientific["available_levels"] == ["ZAFF0"]
    assert scientific["active_level"] == "ZAFF0"
    assert scientific["level_lineage"] == [{"level": "ZAFF0", "extends": None}]
    assert scientific["primitive_contract_hash"]
    assert scientific["sonic_contract_hash"]
    assert load_force_field(result.force_field).metadata["zaff_scientific_state"] == scientific
    assert load_force_field(result.force_field).metadata["pipeline_scientific_state"] == pipeline
    assert len(pipeline["state_sha256"]) == 64
    assert pipeline["inputs"]["final_geometry"] == manifest["geometry_sha256"]
    assert manifest["population_provenance"]["geometry_specific"] is True
    assert manifest["geometry_transfer_reliability"]["status"] in {
        "ACCEPTED",
        "PROVISIONAL_REQUIRES_REVIEW",
        "EXTRAPOLATIVE_REQUIRES_QM_VALIDATION",
    }


def test_initial_zaff0_accepts_xyz_without_parsing_it_as_smiles(tmp_path):
    source = tmp_path / "water-input.xyz"
    write_xyz(
        source,
        ("O", "H", "H"),
        np.asarray(((0.0, 0.0, 0.0), (0.9572, 0.0, 0.0), (-0.2390, 0.9270, 0.0))),
        comment="water",
    )
    backend = _AuditedFakeL0Backend()
    result = initial_zaff0.build_initial_geometry_and_zaff0(
        source,
        tmp_path / "water-from-xyz.xyz",
        lcb26_root=LCB26,
        population_workflow=OracleElectronicPopulationWorkflow(backend),
    )

    manifest = json.loads(Path(result.manifest).read_text(encoding="utf-8"))
    assert manifest["protocol"]["source_kind"] == "xyz"
    assert len(backend.calls) == 1


def test_initial_zaff0_can_use_oracle_empirical_population_fallback(tmp_path):
    result = initial_zaff0.build_initial_geometry_and_zaff0(
        "O",
        tmp_path / "water-empirical.xyz",
        lcb26_root=LCB26,
        population_strategy="empirical",
    )

    assert result.complete
    assert result.population_mode == "ORACLE_ELECTRONEGATIVITY_PAULING"
    manifest = json.loads(Path(result.manifest).read_text(encoding="utf-8"))
    assert manifest["population_provenance"]["qm_calculation_count"] == 0
    assert manifest["population_provenance"]["charge_model"] == (
        "electronegativity estimate"
    )
    assert manifest["population_provenance"]["bond_order_model"] == "Pauling estimate"
    assert manifest["protocol"]["synthon_recalculation"].endswith(
        "ELECTRONEGATIVITY_PAULING"
    )
    model = load_force_field(result.force_field).metadata["diagonal_seed_model"]
    assert model["electronic_observable_level"] == (
        "ORACLE_ELECTRONEGATIVITY_PAULING"
    )
    assert model["charge_source"] == "ORACLE electronegativity estimate"
    assert model["bond_order_source"] == "ORACLE Pauling estimate"


def test_initial_zaff0_reuses_validated_oracle_preparation(tmp_path, monkeypatch):
    output = tmp_path / "prepared-water.xyz"
    prepared = prepare_initial_structure("O", output, lcb26_root=LCB26, source_kind="smiles")
    monkeypatch.setattr(
        initial_zaff0,
        "prepare_initial_structure",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("ORACLE weighted-B preparation was repeated")
        ),
    )
    backend = _AuditedFakeL0Backend()
    result = initial_zaff0.build_initial_geometry_and_zaff0(
        "O",
        output,
        lcb26_root=LCB26,
        population_workflow=OracleElectronicPopulationWorkflow(backend),
        source_kind="smiles",
        prepared_initial=prepared,
    )

    assert result.complete
    assert len(backend.calls) == 1


def test_initial_zaff0_large_mode_assembles_overlapping_l0_fragments(
    tmp_path,
    monkeypatch,
):
    output = tmp_path / "ethane.xyz"
    prepare_initial_structure("CC", output, lcb26_root=LCB26, source_kind="smiles")
    geometry = read_xyz(output)
    atoms = tuple(range(len(geometry.atoms)))
    bonds = _perceived_bonds(geometry)
    midpoint = len(atoms) // 2
    fragments = (
        PopulationFragmentResult(
            identifier="left-core-with-full-halo",
            atoms=atoms,
            core_atoms=atoms[:midpoint],
            cm5_charges_e=tuple(0.0 for _ in atoms),
            mayer_bond_orders=tuple((left, right, 0.9) for left, right in bonds),
        ),
        PopulationFragmentResult(
            identifier="right-core-with-full-halo",
            atoms=atoms,
            core_atoms=atoms[midpoint:],
            cm5_charges_e=tuple(0.0 for _ in atoms),
            mayer_bond_orders=tuple((left, right, 0.9) for left, right in bonds),
        ),
    )
    monkeypatch.setattr(initial_zaff0, "WHOLE_MOLECULE_L0_MAX_HEAVY_ATOMS", 1)
    result = initial_zaff0.build_initial_geometry_and_zaff0(
        "CC",
        output,
        lcb26_root=LCB26,
        population_fragments=fragments,
    )

    assert result.complete
    assert result.population_mode == "OVERLAPPING_L0_FRAGMENTS_PRESERVED"
    manifest = json.loads(Path(result.manifest).read_text(encoding="utf-8"))
    assert manifest["population_provenance"]["overlap_preserved"] is True
    assert manifest["population_provenance"]["fragment_ids"] == [
        "left-core-with-full-halo",
        "right-core-with-full-halo",
    ]
    assert manifest["protocol"]["mixed_population_levels_forbidden"] is True


def test_initial_zaff0_relaxes_only_soft_exocyclic_sonics_and_repopulates(
    tmp_path,
):
    backend = _AuditedFakeL0Backend()
    result = initial_zaff0.build_initial_geometry_and_zaff0(
        "C1CCCCC1O",
        tmp_path / "cyclohexanol.xyz",
        lcb26_root=LCB26,
        population_workflow=OracleElectronicPopulationWorkflow(backend),
    )

    manifest = json.loads(Path(result.manifest).read_text(encoding="utf-8"))
    from matrix_smith import (
        read_gic_definition_from_xyzin,
        sonic_definition_identity_sha256,
    )

    frozen = read_gic_definition_from_xyzin(Path(result.geometry_xyz).with_suffix(".xyzin"))
    relaxation = manifest["zaff_fast_relaxation"]
    assert relaxation["status"] == "CONVERGED"
    assert relaxation["sonic_definition_built_once"] is True
    assert relaxation["torsion_classification_source"] == "SMITH_SONIC_FAMILY"
    assert len(relaxation["frozen_sonic_identity_sha256"]) == 64
    assert relaxation["frozen_sonic_identity_sha256"] == (sonic_definition_identity_sha256(frozen))
    assert relaxation["active_torsion_count"] > 0
    assert relaxation["endocyclic_torsions_active"] is False
    assert all(
        item["ring_type"] == "exocyclic"
        and item["central_mayer_order"] < initial_zaff0.SOFT_EXOCYCLIC_MAYER_ORDER_LIMIT
        for item in relaxation["active_torsions"]
    )
    assert relaxation["maximum_bond_drift_angstrom"] <= 0.002
    assert relaxation["maximum_angle_drift_degrees"] <= 0.2
    assert relaxation["geometry_changed"] is True
    assert manifest["population_provenance"]["calculation_count"] == 2
    assert len(backend.calls) == 2
    np.testing.assert_allclose(
        backend.calls[-1]["coordinates_angstrom"],
        read_xyz(result.geometry_xyz).coordinates_angstrom,
        atol=1.0e-12,
    )
