"""Analytic finite-grain checks; no electronic structure or molecular fit."""
import numpy as np
import pytest

from matrix_kinetics.master_equation import (
    StateMeasure, MasterEquationBuilder, equilibrium_population, rates_from_crp,
    capture_source_from_dissociation,
)
from matrix_kinetics.master_equation.states import C_CM_S


def measure(name="A", counts=(2., 4., 8.), energies=(50., 150., 250.), j=None):
    return StateMeasure(name, energies, np.full(len(counts), 100.), np.log(counts),
                        "common electronic + ZPE origin", ("SAM", "LAM", "rotation"), j)


def test_crp_uses_integrated_counts_and_cm_units():
    state = measure()
    actual = rates_from_crp(state, [0., .5, 2.], degeneracy=2.)
    np.testing.assert_allclose(actual, C_CM_S * 100 * 2 * np.array([0, .5, 2]) / [2, 4, 8])


def test_adapter_omits_empty_bins_without_recounting_symmetry():
    result = dict(energy_bin_edges_cm=[0, 100, 200, 300], density_of_states=[2, 0, 8],
                  density_per_cm=[.02, 0, .08], included_sectors=["SAM", "LAM", "rotation"])
    state = StateMeasure.from_rovibrational_counts("A", result, origin_cm=-600,
                                                 reference="separated reactants", j=.5)
    np.testing.assert_array_equal(state.energy_cm, [-550, -350])
    np.testing.assert_allclose(np.exp(state.log_counts), [2, 8])
    np.testing.assert_array_equal(state.j, [.5, .5])
    with pytest.raises(ValueError):
        state.energy_cm[0] = 4


@pytest.mark.parametrize("j", [None, [0, 0, 0], [.5, .5, 1.5]])
def test_shared_microcanonical_flux_is_conservative_and_reversible(j):
    a, b = measure(j=j), measure("B", (3, 5, 9), j=j)
    builder = MasterEquationBuilder([a, b], 300)
    builder.add_isomerization("A", "B", [0, 1, 2], [0, 1, 2], [1e-12, 2e-12, 3e-12])
    model = builder.build()
    diagnostics = model.diagnostics()
    assert diagnostics["minimum_transfer_rate"] == 0
    assert diagnostics["conservation_relative"] < 1e-14
    assert diagnostics["detailed_balance_relative"] < 1e-14
    equilibrium = equilibrium_population([a, b], 300)
    np.testing.assert_allclose(model.generator @ equilibrium, 0, atol=1e-12)


def test_reaction_rejects_incompatible_energy_grain_and_J():
    a = measure(j=[0, 0, 0])
    for b in (measure("B", energies=[51, 151, 251], j=[0, 0, 0]),
              measure("B", j=[1, 1, 1])):
        with pytest.raises(ValueError, match="matching absolute"):
            MasterEquationBuilder([a, b], 300).add_isomerization("A", "B", [0], [0], [1])
    with pytest.raises(ValueError, match="mix J"):
        MasterEquationBuilder([a, measure("B")], 300)


def test_full_EJ_collisions_and_bath_mixtures_obey_balance():
    state = measure(j=[.5, 1.5, 2.5])
    builder = MasterEquationBuilder([state], 200)
    builder.add_thermal_pairs("A", [0, 1], [1, 2], [3, 7])
    builder.add_thermal_pairs("A", [0, 1], [1, 2], [6, 14])
    model = builder.build()
    assert model.generator[0, 1] == 9
    assert model.generator[1, 2] == 21
    assert model.diagnostics()["detailed_balance_relative"] < 1e-14
    np.testing.assert_allclose(model.generator @ equilibrium_population([state], 200), 0, atol=1e-13)


def test_stationary_injected_branching_has_analytic_solution():
    state = measure(counts=[1], energies=[0])
    builder = MasterEquationBuilder([state], 300)
    model = builder.add_sink("A", "CH", [2]).add_sink("A", "OH", [3]).build()
    result = model.stationary([10])
    np.testing.assert_allclose(result.population, [2])
    assert result.sink_flux == pytest.approx({"CH": 4, "OH": 6})
    assert result.relative_residual < 1e-14
    assert sum(result.sink_flux.values()) == pytest.approx(result.source_total)


def test_propagation_conserves_population_plus_products():
    state = measure(counts=[1], energies=[0])
    model = (MasterEquationBuilder([state], 300)
             .add_sink("A", "CH", [2]).add_sink("A", "OH", [3]).build())
    times = np.array([0, .1, .5, 1.])
    population, products = model.propagate([1], times)
    np.testing.assert_allclose(population[:, 0], np.exp(-5 * times), atol=1e-14)
    np.testing.assert_allclose(products["CH"], .4 * (1 - np.exp(-5 * times)), atol=1e-14)
    np.testing.assert_allclose(population[:, 0] + products["CH"] + products["OH"], 1, atol=1e-14)


def test_multiwell_stationary_solution_and_closed_component_rejection():
    a = measure(counts=[2], energies=[0])
    b = measure("B", counts=[3], energies=[0])
    builder = MasterEquationBuilder([a, b], 300)
    builder.add_isomerization("A", "B", [0], [0], [1 / (100 * C_CM_S)])
    closed = builder.build()
    with pytest.raises(ValueError, match="closed component"):
        closed.stationary([1, 0])
    opened = builder.add_sink("B", "product", [4]).build()
    solution = opened.stationary([1, 0])
    assert solution.sink_flux["product"] == pytest.approx(1)
    assert solution.population[1] == pytest.approx(.25)


def test_common_energy_shift_leaves_reversible_rates_and_populations_unchanged():
    a = measure()
    shifted = StateMeasure("B", a.energy_cm + 50000, a.width_cm, a.log_counts,
                           a.reference, a.sectors)
    np.testing.assert_allclose(equilibrium_population([a], 300),
                               equilibrium_population([shifted], 300), rtol=1e-13)


def test_invalid_measures_and_inputs_fail_explicitly():
    with pytest.raises(ValueError, match="overlap"):
        measure(energies=[0, 1, 2])
    with pytest.raises(ValueError, match="half-integers"):
        measure(j=[.2, .2, .2])
    with pytest.raises(ValueError, match="nonnegative"):
        rates_from_crp(measure(), [1, -1, 1])
    with pytest.raises(ValueError, match="positive finite"):
        MasterEquationBuilder([measure()], 0)
    a = measure()
    b = StateMeasure("B", a.energy_cm, a.width_cm, a.log_counts, "different", a.sectors)
    with pytest.raises(ValueError, match="reference"):
        MasterEquationBuilder([a, b], 300)


def test_capture_injection_uses_reverse_flux_not_bare_thermal_population():
    states = measure()
    rates = np.array([0, 2, 5])
    source = capture_source_from_dissociation(states, rates, 300, total_source=12)
    expected = equilibrium_population([states], 300) * rates
    expected *= 12 / expected.sum()
    np.testing.assert_allclose(source, expected, atol=1e-14)
    assert source[0] == 0
    assert source.sum() == pytest.approx(12)
    with pytest.raises(ValueError, match="reverse dissociation"):
        capture_source_from_dissociation(states, [0, 0, 0], 300, total_source=12)


def test_high_energy_thermal_underflow_does_not_remove_microcanonical_states():
    states = measure(energies=[0, 50000, 100000])
    model = MasterEquationBuilder([states], 10).add_sink("A", "product", [1, 1, 1]).build()
    assert model.size == 3
    np.testing.assert_allclose(model.stationary([0, 0, 2]).population, [0, 0, 2])
