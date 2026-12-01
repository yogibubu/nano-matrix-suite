import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_two_photon_gradient_qualification_uses_global_adjoint() -> None:
    report = json.loads(
        (
            ROOT
            / "docs/science/data/fast-tda-two-photon-gradient-qualification-v1.json"
        ).read_text(encoding="utf-8")
    )
    assert report["schema"] == "matrix.fast_tda.two_photon_gradient_qualification.v1"
    assert report["keymaker"]["protocol_id"] == "fast-tda-two-photon-gradient.v1"
    assert len(report["records"]) == 4
    for record in report["records"]:
        assert record["global_krylov_solves"] == 12
        assert record["directional_krylov_solves_avoided"] == 21 * record["atoms"]
        assert record["maximum_response_residual"] < 1.0e-7
        assert record["maximum_cpscf_residual"] < 1.0e-7
        assert record["translation_residual_au_per_bohr"] < 1.0e-8
