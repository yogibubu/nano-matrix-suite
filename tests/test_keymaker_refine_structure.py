from pathlib import Path

import numpy as np

from matrix_chem.topology.elements import atomic_number
from matrix_oracle import OracleElectronicPopulationWorkflow, refine_structure
from matrix_qm import QMPopulationObservables


ROOT = Path(__file__).resolve().parents[1]
LCB26 = ROOT / "data" / "lcb26"


class _KeymakerFakeL0Backend:
    name = "TEST_KEYMAKER_PORTABLE_L0"

    def calculate(self, atoms, coordinates_angstrom, *, charge, multiplicity, request):
        natoms = len(atoms)
        charges = np.full(natoms, float(charge) / natoms)
        mayer = np.full((natoms, natoms), 0.8)
        np.fill_diagonal(mayer, 0.0)
        electron_count = sum(int(atomic_number(atom) or 0) for atom in atoms) - charge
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


def test_refine_structure_json_contains_actual_trace_and_state(tmp_path: Path) -> None:
    result = refine_structure("NCC(=O)O", tmp_path / "refined.xyz", lcb26_root=LCB26)
    assert result.fragments
    assert all(item["selection_status"] == "ACTUAL_LOCAL_DONOR" for item in result.fragments)
    assert result.validation["open_shell"] is False
    assert result.quality["fallback_status"] == "LOCAL_COMPATIBLE"


def test_keymaker_refine_structure_endpoint_state(tmp_path: Path, monkeypatch) -> None:
    import pytest
    pytest.importorskip("matrix_seraph")
    from matrix_gui import refine_structure_workflow
    from matrix_gui.web_app import KeymakerApplicationState

    monkeypatch.setattr(
        refine_structure_workflow,
        "create_portable_l0_population_workflow",
        lambda **_kwargs: OracleElectronicPopulationWorkflow(_KeymakerFakeL0Backend()),
    )
    state = KeymakerApplicationState(tmp_path)
    snapshot = state.run_refine_structure({
        "root": str(LCB26), "smiles": "O", "declared_level": "AUTO",
    })
    payload = snapshot["refine_structure"]
    assert payload["output_xyz"].endswith("refined.xyz")
    assert payload["visualization_2d"] == "/api/refine-structure-image"
    assert len(payload["rotational_constants_MHz"]) == 3
    assert payload["quality"]["initial_zaff0_complete"] is True
    assert payload["quality"]["population_mode"] == "FINAL_GEOMETRY_WHOLE_MOLECULE_L0"
    assert Path(payload["quality"]["zaff0_force_field"]).is_file()
