import numpy as np
import pytest
from scipy.sparse import csc_matrix
from matrix_kinetics.master_equation import (
    StateMeasure,
    MasterEquationBuilder,
    BathCoupledEquation,
    ExponentialDownOperator,
)
from matrix_kinetics.master_equation.rational_propagation import (
    rational_evolution,
    ShiftedThermalSolver,
)


@pytest.mark.parametrize("frequency", [1.0, 1e6, 1e12, 1e18])
def test_rational_stiff_bath_with_uniform_chemical_exit_matches_exact_decay(frequency):
    states = StateMeasure("A", [50, 150, 250], [100] * 3, np.log([1, 2, 3]), "zero", ("SAM",))
    chemical = MasterEquationBuilder([states], 300).add_sink("A", "P", [2] * 3).build()
    equation = BathCoupledEquation(
        chemical, [("A", ExponentialDownOperator(states, 300, 80, frequency))]
    )
    logs = states.thermal_log_weights(300)
    initial = np.exp(logs - max(logs))
    initial /= sum(initial)
    times = np.array([0, 0.1, 1.0, 10.0])
    rows = csc_matrix([[2.0, 2.0, 2.0]])
    result, diagnostics = rational_evolution(equation, initial, times, np.zeros(3), rows)
    np.testing.assert_allclose(
        result[:, :3], np.exp(-2 * times[:, None]) * initial, rtol=1e-8, atol=2e-12
    )
    np.testing.assert_allclose(result[:, 3], 1 - np.exp(-2 * times), rtol=1e-9, atol=2e-12)
    assert diagnostics["maximum_linear_residual"] < 1e-9


def test_rational_constant_injection_and_counters_match_closed_form():
    states = StateMeasure("A", [50], [100], [0], "zero", ("SAM",))
    equation = MasterEquationBuilder([states], 300).add_sink("A", "P", [3]).build()
    times = np.array([0, 0.1, 1.0, 4.0])
    initial = np.array([1.0])
    source = np.array([4.0])
    result, _ = rational_evolution(equation, initial, times, source, csc_matrix([[3.0]]))
    expected = 4 / 3 + (1 - 4 / 3) * np.exp(-3 * times)
    np.testing.assert_allclose(result[:, 0], expected, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(result[:, 1], 1 + 4 * times - expected, rtol=1e-11, atol=1e-11)


def test_rational_hot_preparation_matches_independent_dense_exponential():
    from scipy.linalg import expm

    states = StateMeasure("A", [50, 150, 250], [100] * 3, np.log([1, 2, 3]), "zero", ("SAM",))
    chemical = MasterEquationBuilder([states], 300).add_sink("A", "P", [1, 3, 7]).build()
    bath = ExponentialDownOperator(states, 300, 80, 2000)
    equation = BathCoupledEquation(chemical, [("A", bath)])
    times = np.array([0, 0.0001, 0.01, 1.0])
    initial = np.array([0, 0, 1.0])
    result, _ = rational_evolution(equation, initial, times, np.zeros(3), csc_matrix([[1, 3, 7]]))
    generator = np.zeros((4, 4))
    generator[:3, :3] = chemical.generator.toarray() + bath.dense_matrix()
    generator[3, :3] = [1, 3, 7]
    expected = np.stack([expm(generator * t) @ np.r_[initial, 0.0] for t in times])
    np.testing.assert_allclose(result, expected, rtol=1e-9, atol=2e-11)


def test_rational_rejects_nothermal_internal_driving():
    states = StateMeasure("A", [50, 150], [100] * 2, [0, 0], "zero", ("SAM",))
    builder = MasterEquationBuilder([states], 300)
    builder.add_directed_transitions("A", "A", [1], [0], [3])
    with pytest.raises(ValueError, match="reversible"):
        ShiftedThermalSolver(builder.build())


@pytest.mark.parametrize("frequency", [1e12, 1e18])
def test_shared_auto_evolution_hot_injection_nonuniform_losses_closes_exact_flux(frequency):
    from matrix_kinetics.master_equation import evolve
    from matrix_kinetics.master_equation.states import HC_OVER_KB_CM_K

    energies = np.array([50.0, 150.0])
    temperature = 300.0
    # Equal thermal weights, nonuniform chemical loss; the high-frequency
    # limiting solution has a rigorously O(chemical/frequency) correction.
    states = StateMeasure(
        "A", energies, [100] * 2, HC_OVER_KB_CM_K * energies / temperature, "zero", ("SAM",)
    )
    chemical = MasterEquationBuilder([states], temperature).add_sink("A", "P", [1, 2]).build()
    equation = BathCoupledEquation(
        chemical, [("A", ExponentialDownOperator(states, temperature, 80, frequency))]
    )
    times = np.array([0.0, 0.1, 1.0, 10.0])
    source = np.array([0.2, 0.3])
    result = evolve(equation, [1, 0], times, source=source, resolved_products=["P"])
    total = 1 / 3 + (1 - 1 / 3) * np.exp(-1.5 * times[1:])
    np.testing.assert_allclose(
        result.populations[1:], np.repeat((total / 2)[:, None], 2, axis=1), rtol=1e-8, atol=1e-10
    )
    np.testing.assert_allclose(
        result.integrated_observables["P"][1:, 0],
        1 + 0.5 * times[1:] - total,
        rtol=1e-8,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        result.integrated_observables["resolved:P"].sum(axis=1),
        result.integrated_observables["P"][:, 0],
        atol=1e-9,
    )
    assert result.maximum_conservation_error < 1e-9
    assert result.propagation_method == "rational-16 thermal split"
    assert result.maximum_linear_residual < 1e-9


def test_rational_multiwell_hot_source_and_products_match_dense_reference():
    from scipy.linalg import expm

    a = StateMeasure("A", [50, 150], [100] * 2, np.log([1, 2]), "zero", ("SAM",))
    b = StateMeasure("B", a.energy_cm, a.width_cm, np.log([2, 3]), "zero", ("SAM",))
    builder = MasterEquationBuilder([a, b], 300)
    builder.add_isomerization("A", "B", [0, 1], [0, 1], [1e-12, 3e-12])
    builder.add_sink("A", "P", [1, 2])
    builder.add_sink("B", "P", [3, 5])
    chemical = builder.build()
    baths = [ExponentialDownOperator(s, 300, 80, f) for s, f in ((a, 2000), (b, 5000))]
    equation = BathCoupledEquation(chemical, list(zip(("A", "B"), baths)))
    initial = np.array([1.0, 0, 0, 0])
    source = np.array([0.0, 0.2, 0.3, 0])
    times = np.array([0, 0.0001, 0.01, 1.0])
    counter = csc_matrix([[1.0, 2, 3, 5]])
    result, _ = rational_evolution(equation, initial, times, source, counter)
    matrix = np.zeros((6, 6))
    matrix[:4, :4] = chemical.generator.toarray()
    matrix[:2, :2] += baths[0].dense_matrix()
    matrix[2:4, 2:4] += baths[1].dense_matrix()
    matrix[:4, 5] = source
    matrix[4, :4] = counter.toarray()[0]
    expected = np.stack([expm(matrix * t) @ np.r_[initial, 0.0, 1.0] for t in times])
    np.testing.assert_allclose(result, expected, rtol=2e-9, atol=3e-11)


@pytest.mark.parametrize("tolerance", [0.0, -1.0, np.nan, np.inf, 1.0])
def test_shifted_solver_rejects_invalid_tolerance(tolerance):
    state = StateMeasure("A", [50.0], [100.0], [0.0], "zero", ("SAM",))
    equation = MasterEquationBuilder([state], 300).build()
    with pytest.raises(ValueError, match="relative tolerance"):
        ShiftedThermalSolver(equation, relative_tolerance=tolerance)


@pytest.mark.parametrize("iterations", [0, -1, 1.5, True])
def test_shifted_solver_rejects_invalid_iteration_budget(iterations):
    state = StateMeasure("A", [50.0], [100.0], [0.0], "zero", ("SAM",))
    equation = MasterEquationBuilder([state], 300).build()
    with pytest.raises(ValueError, match="positive integer"):
        ShiftedThermalSolver(equation, maximum_iterations=iterations)


@pytest.mark.parametrize("shift", [0.0, np.nan, np.inf, complex(1, np.nan)])
def test_shifted_solver_rejects_invalid_shift(shift):
    state = StateMeasure("A", [50.0], [100.0], [0.0], "zero", ("SAM",))
    solver = ShiftedThermalSolver(MasterEquationBuilder([state], 300).build())
    with pytest.raises(ValueError, match="nonzero scalar shift"):
        solver.solve(shift, [1.0])


def test_disconnected_grains_retain_individual_weights_and_chemical_losses():
    n = 2048
    state = StateMeasure("A", np.arange(n) + 0.5, np.ones(n), np.arange(n) * 0.01, "zero", ("SAM",))
    losses = np.linspace(0.1, 2.0, n)
    solver = ShiftedThermalSolver(
        MasterEquationBuilder([state], 300).add_sink("A", "P", losses).build()
    )
    assert solver.groups == n
    np.testing.assert_array_equal(solver.embedding.diagonal(), np.ones(n))
    shift = 2.0 + 3.0j
    rhs = np.linspace(0.2, 1.0, n)
    np.testing.assert_allclose(
        solver.solve(shift, rhs), rhs / (shift + losses), rtol=1e-13, atol=1e-15
    )


def test_weak_transient_populations_retain_relative_accuracy():
    from scipy.linalg import expm
    from matrix_kinetics.master_equation.network import ChemicalMasterEquation

    n = 16
    states = StateMeasure("A", np.arange(n) * 50 + 25, np.full(n, 50.0),
                          np.log(1 + np.arange(n) ** 2), "zero", ("SAM",))
    exits = np.linspace(1.0, 7.0, n)
    chemistry = MasterEquationBuilder([states], 300).add_sink("A", "P", exits).build()
    bath = ExponentialDownOperator(states, 300, 80, 1e6)
    generator = chemistry.generator + csc_matrix(bath.dense_matrix(maximum_states=n))
    equation = ChemicalMasterEquation([states], generator, chemistry.sink_rates, 300)
    times = np.r_[0.0, np.array([1e-6, 1e-4, .01, 1.0, 100.0]) / max(-generator.diagonal())]
    initial = np.eye(n)[-1]
    source = np.ones(n) / n
    augmented = np.zeros((n + 2, n + 2))
    augmented[:n, :n] = generator.toarray()
    augmented[:n, -1] = source
    augmented[n, :n] = exits
    expected = np.stack([expm(augmented * t) @ np.r_[initial, 0.0, 1.0] for t in times])
    actual, diagnostic = rational_evolution(equation, initial, times, source, csc_matrix([exits]))
    reference = expected[:, :-1]
    values = actual[:, :-1]
    significant = abs(reference) >= 1e-10
    np.testing.assert_allclose(values[significant], reference[significant], rtol=1e-5, atol=0)
    np.testing.assert_allclose(values, reference, rtol=0, atol=1e-10)
    assert diagnostic["direct_shifted_solves"] > 0
