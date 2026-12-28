import numpy as np
import pytest
from pathlib import Path

from matrix_architect.electrostatic_refit import ResidualScan, fit_residual_scans, evaluate_scalar_scan
from matrix_zaff.radial import ExpPEPotential


def test_refit_subtracts_electrostatics_and_fixed_terms_once():
    x = np.linspace(.85, 1.15, 23)
    potential = ExpPEPotential(.2, 1.01, 6.7)
    wanted = evaluate_scalar_scan(potential, x)
    electro = np.column_stack((-.1/x, .1/x**2))
    fixed = np.column_stack((.03*x**2, .06*x))
    scan = ResidualScan(x, wanted+electro+fixed, electro, fixed, 11, .1, "synthetic exact reference")
    target = wanted.copy()
    target[:, 0] -= target[11, 0]
    np.testing.assert_allclose(scan.target, target, atol=1e-15)
    result, report = fit_residual_scans([scan], lambda p: ExpPEPotential(*p), [.15, 1., 7.],
                                       ([.01, .8, 4.001], [1., 1.3, 20.]))
    np.testing.assert_allclose(result, [.2, 1.01, 6.7], atol=2e-7)
    assert report["success"]
    assert report["scans"][0]["gradient_rmse"] < 1e-9


def test_independent_energy_anchors_do_not_change_shared_fit():
    x = np.linspace(.9, 1.1, 17)
    y = evaluate_scalar_scan(ExpPEPotential(.3, 1., 6.), x)
    shifted = y.copy()
    shifted[:, 0] += 75.
    scans = [ResidualScan(x, values, np.zeros_like(y), np.zeros_like(y), 8, .1, label)
             for values, label in ((y, "one"), (shifted, "two"))]
    result, _ = fit_residual_scans(scans, lambda p: ExpPEPotential(*p), [.2, 1.01, 6.5],
                                  ([.01, .8, 4.001], [1., 1.3, 20.]))
    np.testing.assert_allclose(result, [.3, 1., 6.], atol=1e-7)


def test_scan_rejects_invalid_input_and_owns_immutable_data():
    x, data = np.arange(3.), np.zeros((3, 2))
    scan = ResidualScan(x, data, data, data, 1, .1, "test")
    data[:] = 9.
    assert not np.any(scan.reference)
    with pytest.raises(ValueError):
        scan.reference[0, 0] = 1.
    with pytest.raises(ValueError):
        ResidualScan(x, data, data, data, 3, .1, "test")
    with pytest.raises(ValueError):
        ResidualScan(x, data, data, data, 1, 0., "test")


def test_water_assessment_requires_se_and_respects_atom_order(tmp_path, monkeypatch):
    if not (Path(__file__).resolve().parents[1] / "tools/benchmarks/refit_water_electrostatics.py").exists():
        pytest.skip("optional benchmark script is not shipped standalone")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools/benchmarks"))
    import refit_water_electrostatics as pilot

    xyz = tmp_path / "water.xyz"
    xyz.write_text("3\nSE test\nH 1 0 0\nO 0 0 0\nH 0 1 0\n")
    def resolve(root, name, *, dataset):
        assert dataset == "SE" and name == "water"
        return xyz
    monkeypatch.setattr(pilot, "resolve_lcb25_geometry", resolve)
    reference = pilot.semiexperimental_water(tmp_path)
    np.testing.assert_allclose(reference["q_angstrom_radian"], [1., 1., np.pi/2])
    report = {"input_sha256": "one", "semiexperimental_reference": reference,
              "optimization": {"trial": [{"start": "test", "final_q": [1.01, 1.01, np.pi/2]}]}}
    assert pilot.comparison_to_se(report)[0]["mean_oh_error_angstrom"] == pytest.approx(.01)
    with pytest.raises(ValueError, match="different input"):
        pilot.comparison_to_se(report, {"input_sha256": "two"})


def test_water_se_override_changes_only_angle_without_mutating_prior(monkeypatch):
    if not (Path(__file__).resolve().parents[1] / "tools/benchmarks/refit_water_electrostatics.py").exists():
        pytest.skip("optional benchmark script is not shipped standalone")
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools/benchmarks"))
    import refit_water_electrostatics as pilot

    water = SimpleNamespace(q0=np.array([.9643088661, .9643111401, 1.9004559209]))
    original = water.q0.copy()
    reference = {"dataset": "SE", "q_angstrom_radian": [.9572638984, .9572638984, 1.8244780609]}
    target = pilot.water_equilibrium_target(water, reference)
    np.testing.assert_array_equal(target[:2], original[:2])
    assert target[2] == reference["q_angstrom_radian"][2]
    np.testing.assert_array_equal(water.q0, original)
    np.testing.assert_array_equal(pilot.water_equilibrium_target(water), original)
    with pytest.raises(ValueError, match="LCB25-SE"):
        pilot.water_equilibrium_target(water, dict(reference, dataset="PCS2"))
