import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_two_photon_qualification_is_sparse_accurate_and_linear() -> None:
    report = json.loads(
        (ROOT / "docs/science/data/tda-two-photon-qualification-v1.json").read_text(
            encoding="utf-8"
        )
    )
    assert report["schema"] == "matrix.tda.two_photon_qualification.v1"
    assert report["dense_parity"]["tensor_max_residual_au"] < 1.0e-9
    assert report["dense_parity"]["response_max_residual"] < 1.0e-9
    damped = report["damped_dense_parity"]
    assert damped["tensor_max_residual_au"] < 1.0e-9
    assert damped["response_max_residual"] < 1.0e-9
    assert damped["linewidth_hartree_fwhm"] == 2.0 * damped["damping_hartree_hwhm"]
    assert 0.75 <= report["fitted_time_exponent"] <= 1.30
    assert 0.75 <= report["damped_resonant_fitted_time_exponent"] <= 1.30
    for item in report["scaling"]:
        size = item["configurations"]
        assert item["hamiltonian_nonzeros"] == 3 * size - 2
        assert item["dipole_nonzeros"] == size
        assert item["maximum_residual"] < 1.0e-8
        assert item["estimated_peak_working_set_bytes"] > 0
    for item in report["damped_resonant_scaling"]:
        assert item["damping_hartree_hwhm"] > 0.0
        assert item["maximum_residual"] < 1.0e-8
        assert item["estimated_peak_working_set_bytes"] > 0
