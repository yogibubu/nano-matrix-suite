import numpy as np
import pytest
from scipy.constants import Boltzmann

from matrix_kinetics.master_equation import (
    StateMeasure, MasterEquationBuilder, ExponentialDownOperator,
    BathCoupledEquation, resolved_bath_operator, bath_collision_frequency,
    isotropic_capture, inverse_power_capture, radial_variational_capture,
    variational_channel_crp, equilibrium_population,
)


def states(n=8):
    return StateMeasure("A", np.arange(n)*100+50, np.full(n, 100.),
                        np.log(np.arange(1, n+1)**2), "common", ("SAM", "rotation"))


def independent_exponential_matrix(state, temperature, alpha, frequency):
    n = state.size
    matrix = np.zeros((n, n))
    logpi = state.thermal_log_weights(temperature)
    for source in range(n):
        for target in range(n):
            if state.energy_cm[target] < state.energy_cm[source]:
                lower = state.energy_cm[target]-state.width_cm[target]/2
                upper = state.energy_cm[target]+state.width_cm[target]/2
                matrix[target, source] = np.exp(-(state.energy_cm[source]-upper)/alpha)-np.exp(-(state.energy_cm[source]-lower)/alpha)
                matrix[source, target] = matrix[target, source]*np.exp(logpi[source]-logpi[target])
    matrix *= frequency/max(1., max(matrix.sum(axis=0)))
    matrix -= np.diag(matrix.sum(axis=0))
    return matrix


@pytest.mark.parametrize("temperature,alpha", [(50., 70.), (300., 200.), (1500., 450.)])
def test_matrix_free_complete_tail_matches_independent_dense_kernel(temperature, alpha):
    state = states()
    kernel = ExponentialDownOperator(state, temperature, alpha, 7.)
    expected = independent_exponential_matrix(state, temperature, alpha, 7.)
    vector = np.linspace(-2, 3, state.size)
    np.testing.assert_allclose(kernel @ vector, expected @ vector, atol=2e-13)
    np.testing.assert_allclose(kernel.rmatvec(vector), expected.T @ vector, atol=2e-13)
    np.testing.assert_allclose(kernel.diagonal_rates, expected.diagonal(), atol=2e-13)
    np.testing.assert_allclose(kernel.dense_matrix(), expected, atol=2e-13)
    np.testing.assert_allclose(kernel.rmatvec(np.ones(state.size)), 0, atol=2e-13)
    np.testing.assert_allclose(kernel @ equilibrium_population([state], temperature), 0, atol=2e-13)
    assert max(-kernel.diagonal_rates) <= 7*(1+1e-13)


def test_small_direct_assembly_preserves_unsorted_state_order_and_bounds_memory():
    ordered = states(5)
    order = [3,0,4,1,2]
    state = StateMeasure('A', ordered.energy_cm[order], ordered.width_cm[order],
                         ordered.log_counts[order], ordered.reference, ordered.sectors)
    kernel = ExponentialDownOperator(state,300,200,7)
    np.testing.assert_allclose(kernel.dense_matrix(), independent_exponential_matrix(state,300,200,7),atol=1e-13)
    with pytest.raises(ValueError,match='bound'):
        ExponentialDownOperator(states(129),300,200,7).dense_matrix()


def test_bath_mixture_stationary_and_propagation_match_explicit_matrix():
    state = states(6)
    builder = MasterEquationBuilder([state], 300)
    chemical = builder.add_sink("A", "product", np.linspace(.2, 1, 6)).build()
    baths = [ExponentialDownOperator(state, 300, 120, 3), ExponentialDownOperator(state, 300, 210, 5)]
    model = BathCoupledEquation(chemical, [("A", bath) for bath in baths])
    dense = chemical.generator.toarray()+sum(independent_exponential_matrix(state, 300, a, z) for a,z in [(120,3), (210,5)])
    source = np.arange(1, 7, dtype=float)
    result = model.stationary(source)
    np.testing.assert_allclose(result.population, np.linalg.solve(-dense, source), rtol=1e-9)
    assert result.sink_flux["product"] == pytest.approx(source.sum(), rel=1e-9)
    initial = np.zeros(6); initial[0] = 1
    population, products = model.propagate(initial, [0, .1, 1])
    np.testing.assert_allclose(population.sum(axis=1)+products["product"], 1, atol=1e-12)
    assert model.diagnostics()["conservation_relative"] < 1e-13


def test_full_EJ_state_evolution_preserves_equilibrium_and_changes_J():
    energy = np.repeat([50., 150., 250.], 3)
    j = np.tile([.5, 1.5, 2.5], 3)
    state = StateMeasure("A", energy, np.full(9, 100.), np.log(2*j+1), "common", ("rotation",), j)
    bath = resolved_bath_operator(state, 300, alpha_cm=130, energy_frequency_s1=4,
                                  angular_frequency_s1=2, angular_width=1)
    model = BathCoupledEquation(MasterEquationBuilder([state], 300).build(), [("A", bath)])
    equilibrium = equilibrium_population([state], 300)
    np.testing.assert_allclose(model.generator @ equilibrium, 0, atol=1e-13)
    vector = np.zeros(9); vector[0] = 1
    assert (model.generator @ vector)[1] > 0
    assert model.diagnostics()["conservation_relative"] < 1e-13


def test_CSE_qualifies_separated_well_kinetics():
    state = states(6)
    # One well with energy-independent chemistry gives an exact chemical mode.
    chemical = MasterEquationBuilder([state], 300).add_sink("A", "product", [.01]*6).build()
    bath = ExponentialDownOperator(state, 300, 200, 100)
    reduction = BathCoupledEquation(chemical, [("A", bath)]).chemical_modes()
    assert reduction.valid
    assert reduction.rates_s1[0, 0] == pytest.approx(-.01, abs=1e-12)
    assert reduction.separation_ratio > 100


def test_collision_frequency_units_and_pressure_scaling():
    args = dict(well_mass_amu=49, bath_mass_amu=28, collision_diameter_angstrom=4)
    frequency = bath_collision_frequency(300, 101325, 1, **args)
    assert 1e8 < frequency < 1e11
    assert bath_collision_frequency(300, 202650, .25, **args) == pytest.approx(.5*frequency)


@pytest.mark.parametrize("power", [3, 4, 6])
def test_numerical_capture_matches_inverse_power_classical_limit(power):
    coefficient = Boltzmann*300*5**power
    analytic = inverse_power_capture(300, 12, coefficient, power)
    evaluator = lambda radius: -coefficient/radius**power
    numerical = isotropic_capture(300, 12, evaluator, (.01, 10000), source="analytic inverse-power validation", energy_nodes=96)
    assert numerical.rate_cm3_molecule_s == pytest.approx(analytic, rel=2e-3)
    variational = radial_variational_capture(300, 12, lambda r: [evaluator(r)], [1], (.01,10000), source="same analytic surface")
    assert variational.rate_cm3_molecule_s >= analytic*(1-1e-8)


def test_variational_channel_count_uses_interior_surface_minimum():
    crp, _ = variational_channel_crp([0, 50, 100], [[-1, 40], [10, 80], [-1, 40]], [1,3], radius_angstrom=[2,3,4])
    np.testing.assert_array_equal(crp, [0, 1, 4])


def test_matrix_free_storage_is_linear_in_number_of_grains():
    kernel = ExponentialDownOperator(states(4096), 300, 200, 1)
    arrays = [value for value in vars(kernel).values() if isinstance(value,np.ndarray)]
    assert all(value.size <= 2*4096 for value in arrays)
    assert sum(value.nbytes for value in arrays) < 512*4096
    assert kernel.shape == (4096,4096)


def test_stiff_bath_keeps_thermal_and_deviation_populations_separate():
    state=states(8)
    sink=np.linspace(.1,.8,8)
    chemical=MasterEquationBuilder([state],300).add_sink('A','products',sink).build()
    equation=BathCoupledEquation(chemical,[('A',ExponentialDownOperator(state,300,200,1e12))])
    source=np.zeros(8);source[-1]=1
    result=equation.stationary(source)
    equilibrium=equilibrium_population([state],300)
    np.testing.assert_allclose(result.population,equilibrium/(sink@equilibrium),rtol=1e-8)
    assert result.relative_residual < 1e-9
    assert result.sink_flux['products']==pytest.approx(1,rel=1e-10)
    assert result.thermal_population is not None and result.nonequilibrium_population is not None
    assert 'deviation' in result.representation


def test_stiff_multiwell_flux_matches_exact_chemical_aggregate():
    a=states(6)
    b=StateMeasure('B',a.energy_cm,a.width_cm,a.log_counts+np.log(2),a.reference,a.sectors)
    from matrix_kinetics.master_equation.states import C_CM_S
    builder=MasterEquationBuilder([a,b],300)
    builder.add_isomerization('A','B',np.arange(6),np.arange(6),.03*np.exp(a.log_counts)/(100*C_CM_S))
    chemical=builder.add_sink('A','product_A',[.1]*6).add_sink('B','product_B',[.2]*6).build()
    equation=BathCoupledEquation(chemical,[(s.well,ExponentialDownOperator(s,300,200,1e12)) for s in (a,b)])
    source=np.zeros(12);source[5]=1
    result=equation.stationary(source)
    expected=np.linalg.solve([[.13,-.015],[-.03,.215]],[1,0])
    np.testing.assert_allclose([sum(result.population[:6]),sum(result.population[6:])],expected,rtol=1e-10)
    assert sum(result.sink_flux.values())==pytest.approx(1,rel=1e-10)


def test_signed_log_tail_handles_extreme_state_count_ratios():
    from scipy.special import logsumexp
    state=StateMeasure('A',[0,1,2],[1,1,1],[0,600,1200],'common',('SAM',))
    kernel=ExponentialDownOperator(state,300,1,7)
    assert not kernel._fast
    logpi=state.thermal_log_weights(300)
    logarithms=np.full((3,3),-np.inf)
    for i in range(3):
        for j in range(i+1,3):
            value=np.log(2*np.sinh(.5))-(j-i)
            logarithms[i,j]=value
            logarithms[j,i]=value+logpi[j]-logpi[i]
    normalization=max(0,float(max(logsumexp(logarithms,axis=0))))
    matrix=7*np.exp(logarithms-normalization)
    matrix-=np.diag(matrix.sum(axis=0))
    vector=np.array([-2.,3.,-4.])
    np.testing.assert_allclose(kernel@vector,matrix@vector,atol=1e-11)
    np.testing.assert_allclose(kernel.rmatvec(vector),matrix.T@vector,atol=1e-11)


def test_analytic_capture_search_checks_multiple_radial_basins():
    from matrix_kinetics.master_equation.capture import _analytic_minimum
    result=_analytic_minimum(lambda x:(x*x-1)**2+.1*x,[-2,2])
    assert result.x < -.9


def test_bath_frequency_reuses_existing_standard_collision_owner():
    from matrix_chem import Phy,get_physical_constants
    from matrix_kinetics.rates import hard_sphere_collision_rate
    coefficient=hard_sphere_collision_rate(49,28,2,2,300,convention='standard')
    density=1000*.4/(get_physical_constants()[Phy.BOLTZMANN]*300)*1e-6
    actual=bath_collision_frequency(300,1000,.4,well_mass_amu=49,bath_mass_amu=28,
                                    collision_diameter_angstrom=4)
    assert actual==coefficient.rate_cm3_molecule_s*density
