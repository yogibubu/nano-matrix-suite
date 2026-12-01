from pathlib import Path

import numpy as np


def test_resident_link_session_exposes_two_photon_gradient() -> None:
    from matrix_link.matrix_gfn2_backend import MatrixGFN2Session

    session = MatrixGFN2Session(("O", "H", "H"), population_analysis="never")
    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (0.7586, 0.0, 0.5043), (-0.7586, 0.0, 0.5043))
    )
    result = session.evaluate_tda_two_photon(
        coordinates, target_state_id=1, spectral_range_ev=20.0
    )
    cached = session.evaluate_tda_two_photon(
        coordinates, target_state_id=1, spectral_range_ev=20.0
    )

    assert result.strength_au > 0.0
    assert result.strength_gradient_au_per_bohr.shape == (9,)
    assert result.maximum_response_residual < 1.0e-8
    assert not result.cache_hit
    assert cached.cache_hit


def test_link_two_photon_protocol_routes_negative_strength_objective(
    monkeypatch, tmp_path: Path
) -> None:
    import matrix_link.tda_two_photon_workflow as workflow

    captured = {}

    def fake_optimize(xyzin_path, **kwargs):
        captured["path"] = xyzin_path
        captured.update(kwargs)
        return "optimized"

    monkeypatch.setattr(workflow, "optimize_geometry", fake_optimize)
    coordinate_model = object()
    result = workflow.optimize_tda_two_photon_strength(
        tmp_path / "water.xyzin",
        run_dir=tmp_path / "run",
        coordinate_model=coordinate_model,
        target_state_id=2,
    )

    assert result == "optimized"
    assert captured["coordinate_model"] is coordinate_model
    backend = captured["backend"]
    assert backend.name == "matrix_gfn2"
    assert backend.electronic_state == 2
    assert backend.state_spin == "two-photon"
    assert backend.properties == ("energy", "gradient")
