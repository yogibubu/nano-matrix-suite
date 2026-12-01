import numpy as np
import pytest
from scipy.special import expit
from matrix_kinetics.master_equation import StateMeasure
from matrix_kinetics.master_equation.molecular_inputs import MicrocanonicalFlux


def test_actual_miller_owner_to_dos_and_shared_lam_rotation_convolution():
    from matrix_trinity import TransitionStateField, solve_transition_state_normal_form
    from matrix_kinetics.advanced_tunneling import miller_cumulative_probability
    from matrix_kinetics.master_equation.states import C_CM_S

    field = TransitionStateField(
        [-100.0, 200.0],
        np.zeros((2,) * 3),
        np.zeros((2,) * 4),
        barrier_energy_cm=1000.0,
        basis_id="ME-handoff-test",
    )
    model = solve_transition_state_normal_form(field)
    energy = np.arange(1050.0, 1151.0)
    result = miller_cumulative_probability(model, energy, [[0]], action_interval=(-2, 2))
    flux = MicrocanonicalFlux.from_miller(result, reference="zero", included_sectors=["SAM"])
    expected = expit(2 * np.pi * (energy - 1100) / 100)
    np.testing.assert_allclose(flux.crp, expected, atol=1e-12)
    completed = flux.convolve_spectrum([0, 2], [1, 2], sector="LAM", zero_point_cm=0)
    completed = completed.convolve_spectrum([0, 1], [1, 3], sector="rotation", zero_point_cm=0)
    exact = np.convolve(np.convolve(expected, [1, 0, 2]), [1, 3])[3 : len(expected)]
    np.testing.assert_allclose(completed.crp, exact, rtol=1e-14)
    states = StateMeasure(
        "A",
        completed.energy_cm,
        np.ones(len(exact)),
        np.zeros(len(exact)),
        "zero",
        ("SAM", "LAM", "rotation"),
    )
    np.testing.assert_allclose(completed.rates(states), C_CM_S * exact, rtol=2e-14)
    with pytest.raises(ValueError, match="already included"):
        completed.convolve_spectrum([0], [1], sector="rotation", zero_point_cm=0)


def test_flux_rejects_canonical_rates_and_unqualified_wl_measurement():
    from types import SimpleNamespace

    with pytest.raises(ValueError, match="microcanonical Miller"):
        MicrocanonicalFlux.from_miller(
            dict(rates_s1=[1]), reference="zero", included_sectors=["SAM"]
        )
    result = dict(
        energies_cm=[0, 1],
        cumulative_probability=[0, 0.2],
        sampling=SimpleNamespace(diagnostics=dict(measurement_complete=False)),
    )
    with pytest.raises(ValueError, match="qualified frozen"):
        MicrocanonicalFlux.from_miller(result, reference="zero", included_sectors=["SAM"])


def test_flux_rejects_origin_sector_and_unqualified_grid_changes():
    flux = MicrocanonicalFlux([0, 1, 2], [0.1, 0.3, 0.5], "zero", ("SAM",), {})
    for reference, sectors, energy, message in [
        ("other", ("SAM",), [0, 1], "reference"),
        ("zero", ("SAM", "LAM"), [0, 1], "sectors"),
        ("zero", ("SAM",), [0.1, 1.1], "grains"),
    ]:
        states = StateMeasure("A", energy, [0.1, 0.1], [0, 0], reference, sectors)
        with pytest.raises(ValueError, match=message):
            flux.rates(states)


def test_classical_rrkm_and_me_call_the_same_bin_count_rate_owner(monkeypatch):
    from matrix_kinetics import rates as owner
    from matrix_kinetics.master_equation import rates_from_crp

    original = owner.microcanonical_log_rate_from_bin_counts
    calls = []

    def spy(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, "microcanonical_log_rate_from_bin_counts", spy)
    points = owner.rrkm_microcanonical_rates(
        {0: np.log(2.0), 1: np.log(4.0)},
        {0: 0.0, 1: 0.0},
        reactant_emin_cm1=0.0,
        reactant_bin_cm1=100.0,
        ts_emin_cm1=0.0,
        ts_bin_cm1=100.0,
        barrier_cm1=0.0,
    )
    # Classical step-counts are N=1 and 2 at the same two source grains.
    states = StateMeasure("A", [50, 150], [100, 100], np.log([2, 4]), "zero", ("SAM",))
    before = len(calls)
    rates = rates_from_crp(states, [1.0, 2.0])
    assert before == 2 and len(calls) == 3
    np.testing.assert_allclose(rates, [point.rate_s1 for point in points], rtol=1e-14)
def test_resolved_crp_grain_average_preserves_linear_integrals():
    from matrix_kinetics.master_equation.molecular_inputs import average_resolved_crp
    x=np.array([0.,2.,5.,10.]);y=2*x+3
    centers=np.array([1.,4.,8.]);widths=np.array([1.,2.,3.])
    np.testing.assert_allclose(average_resolved_crp(x,y,centers,widths),2*centers+3,atol=1e-13)


def test_resolved_crp_closed_threshold_is_explicit():
    from matrix_kinetics.master_equation.molecular_inputs import average_resolved_crp
    with pytest.raises(ValueError,match='outside qualified'):
        average_resolved_crp([0.,10.],[0.,10.],[-1.],[4.])
    value=average_resolved_crp([0.,10.],[0.,10.],[-1.],[4.],closed_below_support=True)
    np.testing.assert_allclose(value,[.125])
    with pytest.raises(ValueError,match='outside qualified'):
        average_resolved_crp([0.,10.],[0.,10.],[10.],[4.],closed_below_support=True)
