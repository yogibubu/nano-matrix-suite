import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_fast_tda_molecular_qualification_covers_both_reference_kinds() -> None:
    report = json.loads(
        (
            ROOT
            / "docs/science/data/fast-tda-molecular-qualification-v1.json"
        ).read_text(encoding="utf-8")
    )
    assert report["schema"] == "matrix.fast_tda.molecular_qualification.v1"
    assert report["open_shell"]["external_energy_parity_passed"]
    assert report["open_shell"]["external_energy_cases"] >= 6
    assert report["open_shell"]["external_energy_roots"] >= 67

    for item in report["closed_shell"]:
        assert item["maximum_response_residual"] < 1.0e-10
        assert item["translation"]["energy_residual_hartree"] < 1.0e-10
        assert item["translation"]["strength_residual_au"] < 1.0e-9
        assert item["rotation"]["energy_residual_hartree"] < 1.0e-10
        assert item["rotation"]["strength_residual_au"] < 1.0e-9
        assert item["rotation"]["tensor_covariance_residual_au"] < 1.0e-9

    for item in report["open_shell"]["derivative_corpus"]:
        assert item["gradient_directional_max_residual_hartree_per_angstrom"] < 1.0e-5
        assert (
            item["directional_hessian"][
                "maximum_absolute_residual_hartree_per_bohr2"
            ]
            < 2.0e-3
        )
        rigid = item["rigid_motion"]
        assert rigid["root_gradient_translation_max_norm_hartree_per_bohr"] < 1.0e-12
        assert rigid["root_gradient_torque_max_norm_hartree"] < 1.0e-8
        assert rigid["translation_norm_hartree_per_bohr"] < 1.0e-12
        assert rigid["torque_norm_hartree"] < 1.0e-8

    coupling = report["open_shell"]["operator_coupling_finite_difference"]
    assert coupling["absolute_residual"] < 1.0e-9
    assert all(item["converged"] for item in report["open_shell"]["meci_corpus"])
