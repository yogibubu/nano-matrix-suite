"""Metric, variational and independent derivative checks of the zero-T solver."""

import numpy as np
import pytest


def model():
    from scipy.linalg import fractional_matrix_power

    overlap = np.array([[1., .1, .03], [.1, 1.2, -.04], [.03, -.04, .9]])
    frame = fractional_matrix_power(overlap, -.5)
    core = np.diag([-1.2, -.5, .3])
    densities = np.array([frame[:, :2] @ frame[:, :2].T, frame[:, :1] @ frame[:, :1].T])

    def state(density):
        total, spin = density.sum(axis=0), density[0]-density[1]
        energy = np.sum(core*total) + .2*np.trace(total@overlap@total@overlap)
        spin_energy = .05*np.trace(spin@overlap@spin@overlap)
        common = core + .4*overlap@total@overlap
        magnetic = .1*overlap@spin@overlap
        return np.array([common+magnetic, common-magnetic]), energy+spin_energy, spin_energy

    return state, overlap, densities


def test_orbital_exponential_gradient_and_metric_constraints():
    from matrix_gfn2.spin_orbital_solver import SpinOrbitalObjective

    state, overlap, density = model()
    objective = SpinOrbitalObjective(state, overlap, (2, 1), density)
    vector = .25*np.sin(np.arange(objective.dimension)+1.)
    direction = np.cos(np.arange(objective.dimension)+1.)
    direction /= np.linalg.norm(direction)
    energy, gradient = objective.evaluate(vector)
    current = objective.last["density"]
    for d, count in zip(current, (2, 1)):
        assert np.trace(d@overlap) == pytest.approx(count, abs=1e-12)
        np.testing.assert_allclose(d@overlap@d, d, atol=1e-12)
    step = 1e-5
    plus = objective.evaluate(vector+step*direction)[0]
    minus = objective.evaluate(vector-step*direction)[0]
    assert gradient@direction == pytest.approx((plus-minus)/(2*step), abs=1e-9)


def test_orbital_solver_lowers_actual_energy_and_reaches_physical_stationarity():
    from matrix_gfn2.spin_orbital_solver import minimize_spin_orbitals

    state, overlap, density = model()
    result = minimize_spin_orbitals(state, overlap, (2, 1), density)
    assert state(result["density"])[1] < state(density)[1] - 1e-5
    assert result["physical_gradient_maximum"] < 1e-6
    for c, f, d in zip(result["orbitals"], result["occupations"], result["density"]):
        np.testing.assert_allclose(c.T@overlap@c, np.eye(len(c)), atol=1e-11)
        np.testing.assert_allclose((c*f)@c.T, d, atol=1e-11)


def test_carbonyl_zero_temperature_recovery_gradient_and_checkpoint(tmp_path, monkeypatch):
    from benchmarks.oracle_spin.calibration_panel import iron_calibration_panel
    from matrix_gfn2 import SpinPolarizedGFN2Calculator as Calculator
    from matrix_gfn2.calculator import ANGSTROM_TO_BOHR
    from matrix_gfn2.spin_hessian import SpinHessianOperator

    case = next(c for c in iron_calibration_panel() if c["name"] == "feII_carbonyl4")
    xyz = np.asarray(case["coordinates_angstrom"])
    options = dict(charge=2, multiplicity=1, maximum_scf_iterations=200,
                   scf_energy_tolerance_hartree=1e-12, scf_wavefunction_tolerance_electron=1e-10)
    warm = Calculator(case["atoms"], **options).evaluate(xyz, compute_gradient=False)
    calc = Calculator(case["atoms"], temperature_kelvin=0., **options)
    checkpoint = tmp_path / "zero-temperature.npz"
    result = calc.evaluate(xyz, initial_density_matrices=(warm.density_alpha, warm.density_beta),
                           recover_scf=True, checkpoint_path=checkpoint)
    assert result.density_solver == "unrestricted-orbital-minimization"
    attempt = result.electronic_quality["scf_recovery"]["attempts"][-1]
    assert attempt["strategy"] == "orbital-minimization"
    assert attempt["diagnostics"]["physical_orbital_gradient_hartree"] < 1e-6
    convergence = result.electronic_quality["scf_convergence"]
    assert convergence["orbital_gradient_maximum_hartree"] == attempt["diagnostics"]["physical_orbital_gradient_hartree"]
    assert convergence["density_step_electron"] == result.density_residual
    direction = np.sin(np.arange(xyz.size)+1.).reshape(xyz.shape)
    direction /= np.linalg.norm(direction)
    # Verified finite-difference step resolves the SCF stationarity noise.
    # The independent gradient and Hessian acceptance bounds are unchanged.
    step = 4e-4
    energies, gradients = [], []
    for sign in (1, -1):
        shifted = Calculator(case["atoms"], temperature_kelvin=0., **options)
        shifted._runtime_scf_control = dict(mixer="orbital-minimization")
        shifted._reuse_density = True
        shifted._geometry_reference = calc._geometry_reference
        r = shifted._evaluate(
            xyz+sign*step/ANGSTROM_TO_BOHR*direction, compute_gradient=True,
        )
        energies.append(r.energy_hartree)
        gradients.append(r.gradient)
    assert np.sum(result.gradient*direction) == pytest.approx((energies[0]-energies[1])/(2*step), abs=1e-5)
    analytic = SpinHessianOperator(calc, xyz, result).apply(direction)
    np.testing.assert_allclose(analytic.total, (gradients[0]-gradients[1])/(2*step), atol=1e-4)
    resumed = Calculator(case["atoms"], temperature_kelvin=0., **options)
    monkeypatch.setattr(resumed, "_evaluate", lambda *a, **k: pytest.fail("completed orbital minimum restarted"))
    # The archived explicit seed identity remains part of the resumed request.
    cached = resumed.evaluate(xyz, initial_density_matrices=(warm.density_alpha, warm.density_beta),
                              recover_scf=True, checkpoint_path=checkpoint)
    assert cached.energy_hartree == result.energy_hartree
    assert cached.electronic_quality["scf_convergence"] == convergence
