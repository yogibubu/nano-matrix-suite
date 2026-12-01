import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "science" / "data" / "sf-tda-meci-qualification-v1.json"


def test_sf_tda_meci_qualification_artifact_is_certified() -> None:
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    assert report["schema"] == "matrix.sf_tda.meci_qualification.v1"
    records = {item["system"]: item for item in report["corpus"]}
    assert set(records) == {"formaldehyde", "ethylene", "allyl", "butadiene"}
    assert {item["multiplicity"] for item in records.values()} == {2, 3}
    assert max(
        item["gradient_directional_max_residual_hartree_per_angstrom"]
        for item in records.values()
    ) < 2.0e-5
    assert max(
        item["rigid_motion"]["translation_norm_hartree_per_bohr"]
        for item in records.values()
    ) < 1.0e-12
    assert max(
        item["rigid_motion"]["torque_norm_hartree"]
        for item in records.values()
    ) < 1.0e-9
    assert report["operator_coupling_finite_difference"]["absolute_residual"] < 1.0e-9

    stress = report["tracking_exchange_stress"]
    assert stress["root_exchange_continuous"]
    assert stress["rotation_continuous"]
    assert stress["root_exchange_minimum_principal_overlap"] > 1.0 - 1.0e-12
    assert stress["rotation_minimum_principal_overlap"] > 1.0 - 1.0e-12

    tracking = report["tracking_restart"]
    assert tracking["minimum_principal_overlap"] > 0.99
    assert tracking["restart_state_ids_equal"]
    assert tracking["restart_energy_max_residual_hartree"] < 1.0e-8
    assert tracking["restart_interstate_max_residual_hartree_per_bohr"] < 1.0e-8

    meci = report["meci"]
    assert meci["converged"]
    assert meci["coordinate_system"] == "SYCART"
    assert meci["branching_rank"] == 2
    assert abs(meci["final_gap_hartree"]) <= 2.0e-5
    assert meci["final_seam_gradient_inf_norm_hartree_per_bohr"] <= 5.0e-4
    meci_corpus = {item["system"]: item for item in report["meci_corpus"]}
    assert set(meci_corpus) == {
        "ethylene_twisted_pyramidalized",
        "ethylene_ethylidene",
        "propene_twisted_pyramidalized",
    }
    for item in meci_corpus.values():
        assert item["converged"]
        assert item["branching_rank"] == 2
        assert abs(item["final_gap_hartree"]) <= item["gap_tolerance_hartree"]
        assert item["final_seam_gradient_inf_norm_hartree_per_bohr"] <= item[
            "seam_tolerance_hartree_per_bohr"
        ]
        assert item["literature_doi"].startswith("10.")
