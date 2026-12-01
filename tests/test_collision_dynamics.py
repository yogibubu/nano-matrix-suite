import numpy as np
import pytest
from scipy.constants import Boltzmann

from matrix_kinetics.collision_dynamics import (
    CollisionSamples,
    allocate_collision_trajectories,
    reweight_collision_trajectories,
    reversible_collision_table,
    sample_adaptive_collision_trajectories,
    sample_collision_trajectories,
)
from matrix_kinetics.master_equation.states import StateMeasure
from matrix_kinetics.master_equation.workflow import _bath_templates
from matrix_mifune.cartesian import AnalyticEvaluation


def test_reweighting_incident_flux_between_temperatures():
    from matrix_mifune.cartesian import KB_HARTREE_PER_KELVIN
    from scipy.special import gammaincc

    state = StateMeasure("A", [50., 50.], [100., 100.], [0., 0.],
                         "zero", ("rotation",), [0, 1])
    rng = np.random.default_rng(719)
    temperatures = (180., 360.)
    boundary = 600. * KB_HARTREE_PER_KELVIN
    batches = []
    for temperature in temperatures:
        energies = KB_HARTREE_PER_KELVIN * temperature * rng.gamma(2., size=(2, 6000))
        events = tuple((i, 1-i if e > boundary else i, e)
                       for i, row in enumerate(energies) for e in row)
        batches.append(CollisionSamples(state, temperature, 5., 12., .25, ((36.,), (40.,)), events))
    target = 260.
    table, coefficients = reweight_collision_trajectories(
        state, target, batches, minimum_effective_samples=4000,
        temperature_independent_bath_preparation=True,
    )
    expected = gammaincc(2, boundary / (KB_HARTREE_PER_KELVIN * target))
    rate = expected * table["encounter_rate_cm3_molecule_s"]
    assert coefficients == pytest.approx({(0, 1): rate, (1, 0): rate}, rel=.025)
    with pytest.raises(ValueError, match="insufficient effective"):
        reweight_collision_trajectories(
            state, 5000., batches, minimum_effective_samples=4000,
            temperature_independent_bath_preparation=True,
        )


def test_flux_adjoint_and_adaptive_allocation_match_direct_perturbation():
    from matrix_kinetics.master_equation.network import MasterEquationBuilder
    from matrix_kinetics.master_equation.solvers import BathCoupledEquation

    state = StateMeasure("A", [50., 150.], [100., 100.], [0., 0.],
                         "zero", ("rotation",), [0, 1])
    source = np.array([1., 0.])

    def equation(transition):
        builder = MasterEquationBuilder([state], 300.)
        builder.add_sink("A", "return", [2., 0.])
        builder.add_sink("A", "product", [0., 3.])
        builder.add_directed_transitions("A", "A", [0], [1], [transition])
        return BathCoupledEquation(builder.build(), [])

    population, probability = equation(2.).stationary_flux_influence(source, "product")
    epsilon = 1e-5
    plus = equation(2. + epsilon).stationary(source).sink_flux["product"]
    minus = equation(2. - epsilon).stationary(source).sink_flux["product"]
    assert (plus - minus) / (2 * epsilon) == pytest.approx(
        population[0] * (probability[1] - probability[0])
    )
    pilot = {(0, 0): 7, (0, 1): 3, (1, 1): 10}
    allocation = allocate_collision_trajectories(
        state, 300., pilot, population, probability, budget=50, minimum_per_grain=10
    )
    np.testing.assert_array_equal(allocation, [40, 10])


def test_reversible_trajectory_coefficients_and_bane_bath_density():
    state = StateMeasure("A", [50., 150.], [100., 100.], np.log([1., 2.]),
                         "zero", ("rotation",), [0, 1])
    temperature = 300.
    encounter = 2e-9
    counts = {(0, 0): 92, (0, 1): 8, (1, 1): 180, (1, 0): 20}
    table, rates = reversible_collision_table(state, temperature, counts, encounter)
    weights = np.exp(state.thermal_log_weights(temperature))
    down = encounter * 28 / (200 + 100 * weights[1] / weights[0])
    up = down * weights[1] / weights[0]
    assert rates == pytest.approx({(0, 1): up, (1, 0): down})
    request = dict(
        bath_gases=[dict(name="He", mole_fraction=.75), dict(name="Ar", mole_fraction=.25)],
        well_bath_parameters=dict(A={
            gas: dict(energy_model="tabulated_joint_ej", collision_model="trajectory",
                      joint_transfer=[{**table, "encounter_rate_cm3_molecule_s": factor * encounter}])
            for gas, factor in [("He", 1.), ("Ar", 2.)]
        }),
    )
    baths = _bath_templates(request, [state], temperature)
    matrix = sum(bath.operator @ np.eye(2) for _, bath in baths)
    density = 1e-6 / (Boltzmann * temperature)
    np.testing.assert_allclose(matrix, 1.25 * density * np.array([[-up, down], [up, -down]]))
    np.testing.assert_allclose(matrix @ weights, 0., atol=1e-9)


def test_mifune_free_flight_counts_null_collisions_and_exports_zero_operator():
    class FreePotential:
        def energy_gradient(self, xyz):
            return AnalyticEvaluation(0., np.zeros_like(xyz))

    state = StateMeasure("A", [0.], [1.], [0.], "zero", ("rotation",), [0])
    potential = FreePotential()
    point = lambda *_: (np.zeros((1, 3)), np.zeros((1, 3)))
    result = sample_collision_trajectories(
        state, 1000., potential, (potential, potential), ([4.], [4.]), point, point,
        well_energy_offset_cm=0., impact_limit_angstrom=.3, separation_angstrom=1.,
        trajectories_per_grain=3, time_step_fs=.5, max_steps=1500,
        energy_tolerance_hartree=1e-12, interaction_tolerance_hartree=1e-12, seed=13,
    )
    assert result.counts == {(0, 0): 3}
    assert result.coefficients_cm3_molecule_s == {}
    assert result.table["downward_probabilities"] == []
    expected_speed_cm_s = 100 * np.sqrt(8 * Boltzmann * 1000 / (np.pi * 2 * 1.6605390666e-27))
    assert result.table["encounter_rate_cm3_molecule_s"] == pytest.approx(
        np.pi * (.3e-8)**2 * expected_speed_cm_s
    )
    request = dict(
        bath_gases=[dict(name="He", mole_fraction=1.)],
        well_bath_parameters=dict(A=dict(He=dict(energy_model="tabulated_joint_ej",
            collision_model="trajectory", joint_transfer=[result.table]))),
    )
    (_, bath), = _bath_templates(request, [state], 1000.)
    np.testing.assert_array_equal(bath.operator @ np.ones(1), [0.])

    adaptive = sample_adaptive_collision_trajectories(
        state, 1000., potential, (potential, potential), ([4.], [4.]), point, point,
        well_energy_offset_cm=0., impact_limit_angstrom=.3, separation_angstrom=1.,
        pilot_per_grain=2, budget=4, minimum_per_grain=2, population=[1.],
        sink_probability=[0.], time_step_fs=.5, max_steps=1500,
        energy_tolerance_hartree=1e-12, interaction_tolerance_hartree=1e-12, seed=13,
    )
    assert adaptive.counts == {(0, 0): 4}
    assert adaptive.table["sampling"]["production_per_grain"] == [4]


def test_mifune_repulsive_encounter_transfers_internal_energy():
    class Diatom:
        def energy_gradient(self, xyz):
            displacement = xyz[1] - xyz[0]
            distance = np.linalg.norm(displacement)
            force_constant = .05
            gradient = force_constant * (distance - 2.) * displacement / distance
            return AnalyticEvaluation(.5 * force_constant * (distance - 2.)**2,
                                      np.stack((-gradient, gradient)))

    class Atom:
        def energy_gradient(self, xyz):
            return AnalyticEvaluation(0., np.zeros_like(xyz))

    class Collision:
        def energy_gradient(self, xyz):
            well = Diatom().energy_gradient(xyz[:2])
            displacement = xyz[2] - xyz[0]
            repulsion = .005 * np.exp(-displacement @ displacement)
            gradient = -2 * repulsion * displacement
            return AnalyticEvaluation(
                well.energy_hartree + repulsion,
                np.vstack((well.gradient_hartree_per_bohr, np.zeros(3)))
                + np.stack((-gradient, np.zeros(3), gradient)),
            )

    def sample_well(index, rng):
        xyz = np.array([[-1., 0., 0.], [1., 0., 0.]])
        return xyz, xyz * index * .0002

    state = StateMeasure("A", [5., 1005.], [10., 1990.], [0., 1.], "zero", ("rotation",), [0, 0])
    result = sample_collision_trajectories(
        state, 1000., Collision(), (Diatom(), Atom()), ([1., 1.], [4.]), sample_well,
        lambda *_: (np.zeros((1, 3)), np.zeros((1, 3))),
        well_energy_offset_cm=0., impact_limit_angstrom=.15, separation_angstrom=2.4,
        trajectories_per_grain=3, time_step_fs=.25, max_steps=1700,
        energy_tolerance_hartree=2e-6, interaction_tolerance_hartree=1e-7, j_width=60, seed=13,
    )
    assert sum(result.counts.values()) == 6
    assert result.counts[0, 1] > 0
    assert result.coefficients_cm3_molecule_s[0, 1] > 0
    assert result.coefficients_cm3_molecule_s[1, 0] > 0
